import { invoke, Resource } from '@tauri-apps/api/core';
import type { FileFilter, PlatformFilesystem } from '@/platform/types';
import { isLoopbackVoiceboxServerUrl, useServerStore } from '@/stores/serverStore';

const MAX_IPC_CHUNK_BYTES = 1024 * 1024;

export const tauriFilesystem: PlatformFilesystem = {
  async saveFile(filename: string, blob: Blob, filters?: FileFilter[]) {
    return tauriFilesystem.saveResponse(
      filename,
      async () => new Response(blob),
      Math.max(1, blob.size),
      filters,
    );
  },

  async saveResponse(
    filename: string,
    getResponse: () => Promise<Response>,
    maxBytes: number,
    filters?: FileFilter[],
  ) {
    if (!Number.isSafeInteger(maxBytes) || maxBytes <= 0) {
      throw new Error('Invalid download size limit');
    }

    const selected = await invoke<{ rid: number; displayName: string } | null>(
      'select_export_file',
      {
        filename,
        filters: filters ?? [],
      },
    );
    if (!selected) return null;

    const output = new Resource(selected.rid);
    const headers = { 'x-export-rid': String(output.rid) };
    let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
    try {
      const response = await getResponse();
      if (!response.body)
        throw new Error('The export response did not contain a downloadable body');
      reader = response.body.getReader();
      const declaredLength = Number(response.headers.get('content-length'));
      if (Number.isSafeInteger(declaredLength) && declaredLength > maxBytes) {
        throw new Error('The exported file exceeds the allowed size');
      }

      let receivedBytes = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        receivedBytes += value.byteLength;
        if (receivedBytes > maxBytes) {
          throw new Error('The exported file exceeds the allowed size');
        }

        for (let offset = 0; offset < value.byteLength; offset += MAX_IPC_CHUNK_BYTES) {
          const chunk = value.subarray(offset, offset + MAX_IPC_CHUNK_BYTES);
          await invoke('write_export_chunk', chunk, { headers });
        }
      }
      await invoke('finish_export_file', { rid: output.rid });
    } catch (error) {
      await reader?.cancel(error).catch(() => undefined);
      await output.close().catch(() => undefined);
      throw error;
    } finally {
      reader?.releaseLock();
    }
    return { displayName: selected.displayName, outcome: 'saved' };
  },

  async openPath(path: string) {
    const connection = useServerStore.getState();
    if (!isLoopbackVoiceboxServerUrl(connection.serverUrl)) {
      throw new Error('Remote server directories cannot be opened on this computer');
    }
    await invoke('open_directory', { path, connectionId: connection.connectionId });
  },

  async pickDirectory(title: string) {
    const { open } = await import('@tauri-apps/plugin-dialog');
    const selected = await open({ directory: true, title });
    if (!selected) return null;
    const dir = typeof selected === 'string' ? selected : (selected as { path: string }).path;
    return dir || null;
  },
};
