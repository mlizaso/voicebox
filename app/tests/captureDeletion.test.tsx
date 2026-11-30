import { afterEach, expect, mock, spyOn, test } from 'bun:test';
import {
  defaultScheduler,
  notifyManager,
  QueryClient,
  QueryClientProvider,
} from '@tanstack/react-query';
import {
  createMemoryHistory,
  createRootRoute,
  createRouter,
  RouterContextProvider,
} from '@tanstack/react-router';
import { I18nextProvider } from 'react-i18next';
import { act, create, type ReactTestRenderer } from 'react-test-renderer';
import { CapturesTab } from '../src/components/CapturesTab/CapturesTab';
import * as alert from '../src/components/ui/alert-dialog';
import { apiClient } from '../src/lib/api/client';
import type { CaptureResponse } from '../src/lib/api/types';
import { PlatformProvider } from '../src/platform/PlatformContext';
import type { Platform } from '../src/platform/types';
import { useServerStore } from '../src/stores/serverStore';
import { testI18n } from './testI18n';

const originalWindow = globalThis.window;
const originalDocument = globalThis.document;
let renderer: ReactTestRenderer | undefined;
const client = new QueryClient({ defaultOptions: { queries: { staleTime: Infinity } } });

afterEach(() => {
  act(() => renderer?.unmount());
  renderer = undefined;
  client.clear();
  mock.restore();
  notifyManager.setScheduler(defaultScheduler);
  Object.assign(globalThis, { window: originalWindow, document: originalDocument });
});

test('confirming a capture deletion after a new dictation arrives removes the original capture', async () => {
  const makeCapture = (id: string): CaptureResponse => ({
    id,
    audio_path: `${id}.wav`,
    source: 'dictation',
    transcript_raw: `Transcript ${id}`,
    created_at: '2026-01-01T12:00:00Z',
  });
  const original = makeCapture('original');
  const incoming = makeCapture('incoming');
  let captures = [original];
  spyOn(apiClient, 'listCaptures').mockImplementation(async () => ({
    items: captures,
    total: captures.length,
  }));
  spyOn(apiClient, 'deleteCapture').mockImplementation(async (id) => {
    captures = captures.filter((capture) => capture.id !== id);
    return { message: 'Capture deleted' };
  });
  client.setQueryData(['profiles'], []);
  client.setQueryData(['settings', 'captures'], { hotkey_enabled: false });
  client.setQueryData(['capture-readiness'], { stt: { ready: true }, llm: { ready: true } });
  const events = new EventTarget();
  const platform = {
    metadata: { isTauri: true },
    dictation: {
      checkInputMonitoringPermission: async () => true,
      checkAccessibilityPermission: async () => true,
    },
    events: {
      subscribe: (name: string, handler: (payload: unknown) => void) => {
        const listener = (event: Event) => handler((event as CustomEvent).detail);
        events.addEventListener(name, listener);
        return () => events.removeEventListener(name, listener);
      },
    },
  } as unknown as Platform;
  const router = createRouter({ routeTree: createRootRoute(), history: createMemoryHistory() });
  Object.assign(globalThis, { window: new EventTarget(), document: new EventTarget() });
  notifyManager.setScheduler(queueMicrotask);
  // Render the dialog's controls inline since the test renderer has no DOM portal.
  spyOn(alert, 'AlertDialogContent').mockImplementation((({ children }) => (
    <>{children}</>
  )) as typeof alert.AlertDialogContent);
  spyOn(alert, 'AlertDialogCancel').mockReturnValue(null);
  await act(async () => {
    renderer = create(
      <RouterContextProvider router={router}>
        <QueryClientProvider client={client}>
          <PlatformProvider platform={platform}>
            <I18nextProvider i18n={testI18n}>
              <CapturesTab />
            </I18nextProvider>
          </PlatformProvider>
        </QueryClientProvider>
      </RouterContextProvider>,
    );
  });
  const root = renderer!.root;
  const click = (label: string) => {
    root
      .findAllByType('button')
      .find((button) => button.children.includes(label))!
      .props.onClick({});
  };
  expect(root.findByType('textarea').props.defaultValue).toBe(original.transcript_raw);
  act(() => click('captures.actions.delete'));
  expect(root.findByType(alert.AlertDialog).props.open).toBe(true);
  await act(async () => {
    captures = [incoming, original];
    events.dispatchEvent(
      new CustomEvent('capture:created', {
        detail: { capture: incoming, connectionId: useServerStore.getState().connectionId },
      }),
    );
  });
  expect(root.findByType('textarea').props.defaultValue).toBe(incoming.transcript_raw);
  await act(async () => click('common.delete'));
  expect(captures.map((capture) => capture.id)).toEqual([incoming.id]);
});
