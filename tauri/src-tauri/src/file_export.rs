use serde::Deserialize;
use std::borrow::Cow;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::ipc::{InvokeBody, Request};
use tauri::{Manager, Resource, ResourceId, WebviewWindow};
use tauri_plugin_dialog::DialogExt;
use tempfile::NamedTempFile;

struct FileExport {
    destination: PathBuf,
    staged: Mutex<NamedTempFile>,
    existing_permissions: Option<std::fs::Permissions>,
}

impl Resource for FileExport {}

impl FileExport {
    fn new(destination: PathBuf) -> io::Result<Self> {
        // Follow an existing file link just as opening the selected file for writing would.
        let (destination, existing_permissions) = match std::fs::canonicalize(&destination) {
            Ok(path) => {
                let metadata = std::fs::metadata(&path)?;
                if !metadata.is_file() {
                    return Err(io::Error::other("Select a regular file for the export"));
                }
                OpenOptions::new().write(true).open(&path)?;
                (path, Some(metadata.permissions()))
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound && !destination.is_symlink() => {
                (destination, None)
            }
            Err(error) => return Err(error),
        };
        let parent = destination
            .parent()
            .ok_or_else(|| io::Error::other("The selected file has no parent directory"))?;
        let mut builder = tempfile::Builder::new();
        builder.prefix(".voicebox-export-");
        #[cfg(unix)]
        if existing_permissions.is_none() {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(std::fs::Permissions::from_mode(0o666));
        }
        let staged = builder.tempfile_in(parent)?;
        Ok(Self {
            destination,
            staged: Mutex::new(staged),
            existing_permissions,
        })
    }

    fn write(&self, data: &[u8]) -> io::Result<()> {
        self.staged
            .lock()
            .map_err(|_| io::Error::other("Export file lock poisoned"))?
            .write_all(data)
    }

    fn finish(self) -> io::Result<()> {
        let staged = self
            .staged
            .into_inner()
            .map_err(|_| io::Error::other("Export file lock poisoned"))?;
        if let Some(permissions) = self.existing_permissions {
            staged.as_file().set_permissions(permissions)?;
        }
        staged.as_file().sync_all()?;
        staged.persist(self.destination)?;
        Ok(())
    }
}

#[derive(serde::Deserialize)]
pub struct FileFilter {
    name: String,
    extensions: Vec<String>,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportSelection {
    rid: ResourceId,
    display_name: String,
}

#[tauri::command]
pub async fn select_export_file(
    window: WebviewWindow,
    filename: String,
    filters: Vec<FileFilter>,
) -> Result<Option<ExportSelection>, String> {
    let suggested = Path::new(&filename);
    let mut dialog = window.dialog().file().set_parent(&window);
    if let Some(name) = suggested.file_name() {
        dialog = dialog.set_file_name(name.to_string_lossy());
    }
    if let Some(parent) = suggested.parent().filter(|p| p.is_absolute()) {
        dialog = dialog.set_directory(parent);
    }
    for filter in filters {
        let extensions: Vec<_> = filter.extensions.iter().map(String::as_str).collect();
        dialog = dialog.add_filter(filter.name, &extensions);
    }
    let Some(selected) = dialog.blocking_save_file() else {
        return Ok(None);
    };
    let path = selected.into_path().map_err(|e| e.to_string())?;
    let display_name = path
        .file_name()
        .ok_or("The selected file has no name")?
        .to_string_lossy()
        .into_owned();
    // Only this webview receives a handle. The native dialog owns the destination,
    // and the sibling temporary file never enters the renderer's filesystem scope.
    let export = FileExport::new(path).map_err(|e| e.to_string())?;
    let rid = window.resources_table().add(export);
    Ok(Some(ExportSelection { rid, display_name }))
}

#[tauri::command]
pub async fn write_export_chunk(window: WebviewWindow, request: Request<'_>) -> Result<(), String> {
    let rid: ResourceId = request
        .headers()
        .get("x-export-rid")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse().ok())
        .ok_or("Missing export file handle")?;
    let export = window
        .resources_table()
        .get::<FileExport>(rid)
        .map_err(|e| e.to_string())?;
    let data: Cow<'_, [u8]> = match request.body() {
        InvokeBody::Raw(data) => Cow::Borrowed(data),
        // Tauri's postMessage fallback serializes a binary body as a byte array.
        InvokeBody::Json(data) => {
            Cow::Owned(Vec::<u8>::deserialize(data).map_err(|e| e.to_string())?)
        }
    };
    export.write(&data).map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn finish_export_file(window: WebviewWindow, rid: ResourceId) -> Result<(), String> {
    let export = window
        .resources_table()
        .take::<FileExport>(rid)
        .map_err(|e| e.to_string())?;
    let export = Arc::try_unwrap(export).map_err(|_| "Export still has a write in progress")?;
    export.finish().map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn interrupted_export_preserves_the_previous_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("profile.voicebox.zip");
        fs::write(&path, b"previous export").unwrap();
        let mut resources = tauri::ResourceTable::default();
        let rid = resources.add(FileExport::new(path.clone()).unwrap());
        resources
            .get::<FileExport>(rid)
            .unwrap()
            .write(b"unfinished")
            .unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"previous export");
        resources.close(rid).unwrap();
        assert!(resources.get::<FileExport>(rid).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"previous export");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn completed_export_publishes_every_chunk_and_survives_another_cancellation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("audio.wav");
        let cancelled = FileExport::new(path.clone()).unwrap();
        cancelled.write(b"incomplete").unwrap();
        assert!(!path.exists());
        fs::write(&path, b"previous").unwrap();
        let completed = FileExport::new(path.clone()).unwrap();
        completed.write(b"first").unwrap();
        completed.write(b"second").unwrap();
        completed.finish().unwrap();
        drop(cancelled);
        assert_eq!(fs::read(&path).unwrap(), b"firstsecond");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn publication_failure_preserves_the_destination_and_removes_the_staged_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("story.wav");
        let export = FileExport::new(path.clone()).unwrap();
        export.write(b"finished").unwrap();
        fs::create_dir(&path).unwrap();
        fs::write(path.join("original"), b"keep").unwrap();
        assert!(export.finish().is_err());
        assert_eq!(fs::read(path.join("original")).unwrap(), b"keep");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn replacing_through_a_file_link_preserves_the_link_and_target_mode() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("original.wav");
        let link = dir.path().join("selected.wav");
        fs::write(&target, b"previous").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o640)).unwrap();
        symlink(&target, &link).unwrap();
        let export = FileExport::new(link.clone()).unwrap();
        export.write(b"finished").unwrap();
        export.finish().unwrap();
        assert!(link.is_symlink());
        assert_eq!(
            fs::metadata(&target).unwrap().permissions().mode() & 0o777,
            0o640
        );
        assert_eq!(fs::read(&target).unwrap(), b"finished");
    }
}
