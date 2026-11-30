import { afterEach, expect, mock, spyOn, test } from 'bun:test';
import {
  defaultScheduler,
  notifyManager,
  QueryClient,
  QueryClientProvider,
} from '@tanstack/react-query';
import { I18nextProvider } from 'react-i18next';
import { act, create, type ReactTestRenderer } from 'react-test-renderer';
import { HistoryTable } from '../src/components/History/HistoryTable';
import { apiClient } from '../src/lib/api/client';
import type {
  GenerationVersionResponse,
  HistoryResponse,
  StoryItemDetail,
} from '../src/lib/api/types';
import { useStory } from '../src/lib/hooks/useStories';
import { PlatformProvider } from '../src/platform/PlatformContext';
import type { Platform } from '../src/platform/types';
import { usePlayerStore } from '../src/stores/playerStore';
import { testI18n } from './testI18n';

const originalDocument = globalThis.document;
const originalObserver = globalThis.IntersectionObserver;
const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
let renderer: ReactTestRenderer | undefined;

afterEach(() => {
  act(() => renderer?.unmount());
  renderer = undefined;
  client.clear();
  usePlayerStore.getState().reset();
  mock.restore();
  notifyManager.setScheduler(defaultScheduler);
  Object.assign(globalThis, { document: originalDocument, IntersectionObserver: originalObserver });
});

test('selecting a default take in history refreshes the open story using that generation', async () => {
  let duration = 2;
  const makeVersion = (id: string, isDefault: boolean): GenerationVersionResponse => ({
    id,
    generation_id: 'generation',
    label: id,
    audio_path: `${id}.wav`,
    is_default: isDefault,
    created_at: '2026-01-01T12:00:00Z',
  });
  const original = makeVersion('original', true);
  const longer = makeVersion('longer', false);
  spyOn(apiClient, 'listHistory').mockImplementation(async () => ({
    total: 1,
    items: [
      {
        id: 'generation',
        profile_id: 'voice',
        profile_name: 'Voice',
        text: 'Transcript',
        language: 'en',
        status: 'completed',
        duration,
        created_at: original.created_at,
        versions: [original, longer],
      },
    ],
  }));
  spyOn(apiClient, 'setDefaultVersion').mockImplementation(async (_generationId, versionId) => {
    expect(versionId).toBe(longer.id);
    duration = 5;
    return { ...longer, is_default: true };
  });
  spyOn(apiClient, 'getStory').mockImplementation(async (id) => ({
    id,
    name: 'Story',
    created_at: original.created_at,
    updated_at: original.created_at,
    items: [{ generation_id: 'generation', duration } as StoryItemDetail],
  }));
  function StoryDuration() {
    const { data } = useStory('story');
    return <output>{data?.items[0].duration}</output>;
  }
  Object.assign(globalThis, { document: new EventTarget() });
  notifyManager.setScheduler(queueMicrotask);
  await act(async () => {
    renderer = create(
      <QueryClientProvider client={client}>
        <PlatformProvider platform={{} as Platform}>
          <I18nextProvider i18n={testI18n}>
            <HistoryTable />
            <StoryDuration />
          </I18nextProvider>
        </PlatformProvider>
      </QueryClientProvider>,
    );
  });
  const root = renderer!.root;
  expect(root.findByType('output').children).toEqual(['2']);
  act(() =>
    root
      .findAllByType('button')
      .find((button) => button.props['aria-label'] === 'Toggle versions')!
      .props.onClick(),
  );
  await act(async () => {
    root
      .findAllByType('button')
      .find((button) =>
        button.findAllByType('span').some((label) => label.children.includes(longer.label)),
      )!
      .props.onClick();
  });
  expect(root.findByType('output').children).toEqual(['5']);
});

test('history refreshes existing rows across all loaded pages after a favorite changes', async () => {
  let records: HistoryResponse[] = Array.from({ length: 21 }, (_, i) => ({
    id: String(i),
    text: `Transcript ${i}`,
    profile_id: 'voice',
    profile_name: 'Voice',
    language: 'en',
    status: 'completed',
    created_at: '2026-01-01T12:00:00Z',
    is_favorited: false,
  }));
  spyOn(apiClient, 'listHistory').mockImplementation(async ({ offset = 0, limit = 20 } = {}) => ({
    items: records.slice(offset, offset + limit),
    total: records.length,
  }));
  spyOn(apiClient, 'toggleFavorite').mockImplementation(async (id) => {
    const is_favorited = !records.find((record) => record.id === id)!.is_favorited;
    records = records.map((record) => (record.id === id ? { ...record, is_favorited } : record));
    return { is_favorited };
  });
  let intersect!: () => void;
  Object.assign(globalThis, {
    document: new EventTarget(),
    IntersectionObserver: class {
      constructor(private callback: (entries: { isIntersecting: boolean }[]) => void) {}
      observe() {
        intersect = () => this.callback([{ isIntersecting: true }]);
      }
      disconnect() {}
    },
  });
  notifyManager.setScheduler(queueMicrotask);
  await act(async () => {
    renderer = create(
      <QueryClientProvider client={client}>
        <PlatformProvider platform={{} as Platform}>
          <I18nextProvider i18n={testI18n}>
            <HistoryTable />
          </I18nextProvider>
        </PlatformProvider>
      </QueryClientProvider>,
      {
        createNodeMock: ({ props }) =>
          props.className === 'flex items-center justify-center py-4' ? {} : null,
      },
    );
  });
  const root = renderer!.root;
  const transcripts = () => root.findAllByType('textarea').map((field) => field.props.value);
  const initialTranscripts = records.map((record) => record.text);
  expect(transcripts()).toEqual(initialTranscripts.slice(0, 20));
  // A new generation moves the last row of the first page onto the second page.
  records = [{ ...records[0], id: 'newest', text: 'Newest transcript' }, ...records];
  await act(async () => intersect());
  expect(transcripts()).toEqual(initialTranscripts);
  const favorites = () =>
    root
      .findAllByType('button')
      .filter((button) => ['Favorite', 'Unfavorite'].includes(button.props['aria-label']));
  await act(async () => favorites()[0].props.onClick());
  await act(async () => favorites().at(-1)!.props.onClick());
  expect(records.filter((record) => record.is_favorited).map((record) => record.id)).toEqual([
    '0',
    '20',
  ]);
  expect(transcripts()).toEqual(records.map((record) => record.text));
  expect(favorites().map((button) => button.props['aria-label'])).toEqual(
    records.map((record) => (record.is_favorited ? 'Unfavorite' : 'Favorite')),
  );
});
