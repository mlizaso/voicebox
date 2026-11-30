import { afterEach, expect, mock, test } from 'bun:test';
import { tauriFilesystem } from '../../tauri/src/platform/filesystem';

const originalWindow = globalThis.window;
const selection = { rid: 19, displayName: 'selected.wav' };

function mockNative(
  invoke: (
    command: string,
    args: unknown,
    options?: { headers?: Record<string, string> },
  ) => unknown,
) {
  Object.assign(globalThis, { window: { __TAURI_INTERNALS__: { invoke } } });
}

afterEach(() => {
  Object.assign(globalThis, { window: originalWindow });
});

test('publishes the complete export after bounded binary writes to the selected native handle', async () => {
  const commands: string[] = [];
  const chunks: Uint8Array[] = [];
  const filters = [{ name: 'Audio', extensions: ['wav'] }];
  mockNative((command, args, options) => {
    commands.push(command);
    if (command === 'select_export_file') {
      expect(args).toEqual({ filename: 'suggested.wav', filters });
      return selection;
    }
    if (command === 'write_export_chunk') {
      if (!(args instanceof Uint8Array)) throw new Error('Expected a binary IPC body');
      expect(options?.headers?.['x-export-rid']).toBe(String(selection.rid));
      chunks.push(args);
    } else {
      expect(args).toEqual({ rid: selection.rid });
    }
  });

  const bytes = new Uint8Array(1024 * 1024 + 3);
  bytes.set([1, 2, 3, 4], bytes.length - 4);
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(bytes);
      controller.close();
    },
  });
  const result = await tauriFilesystem.saveResponse(
    'suggested.wav',
    async () => new Response(body),
    bytes.length,
    filters,
  );
  expect(result).toEqual({ displayName: 'selected.wav', outcome: 'saved' });
  expect(commands).toEqual([
    'select_export_file',
    'write_export_chunk',
    'write_export_chunk',
    'finish_export_file',
  ]);
  expect(chunks.map((chunk) => chunk.length)).toEqual([1024 * 1024, 3]);
  expect(Buffer.concat(chunks).equals(bytes)).toBe(true);
});

test.each([
  'upstream',
  'size limit',
  'disk',
])('abandons a partial export on %s failure', async (failure) => {
  const commands: string[] = [];
  mockNative((command, args) => {
    commands.push(command);
    if (command === 'select_export_file') return selection;
    if (command === 'write_export_chunk' && failure === 'disk') throw new Error('disk full');
    if (command === 'plugin:resources|close') expect(args).toEqual({ rid: selection.rid });
  });
  let first = true;
  const body = new ReadableStream<Uint8Array>(
    {
      pull(controller) {
        if (!first && failure === 'upstream') controller.error(new Error('connection interrupted'));
        else controller.enqueue(Uint8Array.of(1, 2));
        first = false;
      },
    },
    { highWaterMark: 0 },
  );
  const result = tauriFilesystem.saveResponse('file.wav', async () => new Response(body), 3);
  await expect(result).rejects.toThrow(
    failure === 'upstream'
      ? 'connection interrupted'
      : failure === 'disk'
        ? 'disk full'
        : 'allowed size',
  );
  expect(commands).toEqual(['select_export_file', 'write_export_chunk', 'plugin:resources|close']);
  expect(body.locked).toBe(false);
});

test('cancelling the native dialog skips the download', async () => {
  const getResponse = mock(async () => new Response('audio'));
  mockNative((command) => {
    expect(command).toBe('select_export_file');
    return null;
  });
  expect(await tauriFilesystem.saveResponse('file.wav', getResponse, 5)).toBeNull();
  expect(getResponse).not.toHaveBeenCalled();
});
