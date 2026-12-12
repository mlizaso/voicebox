import { afterEach, beforeEach, expect, mock, spyOn, test } from 'bun:test';
import { QueryClientProvider } from '@tanstack/react-query';
import {
  createMemoryHistory,
  createRootRoute,
  createRouter,
  RouterContextProvider,
} from '@tanstack/react-router';
import { I18nextProvider } from 'react-i18next';
import { act, create, type ReactTestRenderer } from 'react-test-renderer';
import { FloatingGenerateBox } from '../src/components/Generation/FloatingGenerateBox';
import { apiClient } from '../src/lib/api/client';
import type { GenerationResponse, ModelStatusListResponse } from '../src/lib/api/types';
import { useGenerationForm } from '../src/lib/hooks/useGenerationForm';
import { queryClient } from '../src/lib/queryClient';
import { useGenerationStore } from '../src/stores/generationStore';
import { useServerStore } from '../src/stores/serverStore';
import { useUIStore } from '../src/stores/uiStore';
import { testI18n } from './testI18n';

let renderer: ReactTestRenderer | undefined;

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

function connect(connectionId: string) {
  useServerStore.getState().setConnection({
    connectionId,
    serverUrl: 'http://127.0.0.1:17493',
    remoteApiToken: '',
    mode: 'local',
  });
}

beforeEach(() => {
  queryClient.clear();
  connect('generation-original');
  spyOn(apiClient, 'getGenerationSettings').mockResolvedValue({
    max_chunk_chars: 800,
    crossfade_ms: 50,
    normalize_audio: true,
    autoplay_on_generate: false,
  });
});

afterEach(() => {
  act(() => renderer?.unmount());
  renderer = undefined;
  mock.restore();
  queryClient.clear();
  useGenerationStore.setState({ pendingGenerationIds: new Set(), isGenerating: false });
});

async function mountGeneration() {
  let generation!: ReturnType<typeof useGenerationForm>;
  const onSuccess = mock((_id: string) => {});
  function Generation() {
    generation = useGenerationForm({ onSuccess });
    return null;
  }
  await act(async () => {
    renderer = create(
      <QueryClientProvider client={queryClient}>
        <Generation />
      </QueryClientProvider>,
    );
  });
  return {
    onSuccess,
    get generation() {
      return generation;
    },
  };
}

test('generation preflight cannot send original text to a newly selected connection', async () => {
  const status = deferred<ModelStatusListResponse>();
  spyOn(apiClient, 'getModelStatus').mockImplementation(() => status.promise);
  const generate = spyOn(apiClient, 'generateSpeech').mockResolvedValue({
    id: 'wrong-server',
  } as GenerationResponse);
  const form = await mountGeneration();
  let pending!: Promise<void>;
  await act(async () => {
    const { form: fields, handleSubmit } = form.generation;
    fields.setValue('text', 'private original text');
    pending = fields.handleSubmit((data) => handleSubmit(data, 'original-profile'))();
  });
  expect(form.generation.isPending).toBe(true);
  await act(async () => connect('generation-replacement'));
  expect(useServerStore.getState().connectionId).toBe('generation-replacement');
  await act(async () => {
    status.resolve({ models: [] });
    await pending;
  });
  expect(generate).not.toHaveBeenCalled();
  expect(form.generation.isPending).toBe(false);
  expect(form.onSuccess).not.toHaveBeenCalled();
  expect(useGenerationStore.getState().pendingGenerationIds.size).toBe(0);
});

test.each([
  'draft',
  'profile',
  'unchanged',
])('Compose only replaces the original draft (%s)', async (change) => {
  const originalWindow = globalThis.window;
  const originalDocument = globalThis.document;
  const { selectedProfileId, selectedEngine } = useUIStore.getState();
  const response = deferred<{ text: string; model_size: string }>();
  const compose = spyOn(apiClient, 'composeWithPersonality').mockImplementation(
    () => response.promise,
  );
  const router = createRouter({ routeTree: createRootRoute(), history: createMemoryHistory() });
  const profiles = ['first', 'second'].map((id) => ({ id, name: id, personality: 'Friendly' }));
  queryClient.setQueryData(['profiles'], profiles);
  for (const profile of profiles) queryClient.setQueryData(['profiles', profile.id], profile);
  queryClient.setQueryData(['effectPresets'], []);
  useUIStore.setState({ selectedProfileId: 'first', selectedEngine: 'qwen' });
  Object.assign(globalThis, {
    window: Object.assign(new EventTarget(), { setTimeout, clearTimeout }),
    document: new EventTarget(),
  });
  try {
    await act(async () => {
      renderer = create(
        <RouterContextProvider router={router}>
          <QueryClientProvider client={queryClient}>
            <I18nextProvider i18n={testI18n}>
              <FloatingGenerateBox />
            </I18nextProvider>
          </QueryClientProvider>
        </RouterContextProvider>,
      );
    });
    const root = renderer!.root;
    const text = () => root.findByType('textarea').props;
    await act(async () => text().onChange('original'));
    await act(async () => {
      root.findByProps({ 'aria-label': 'generation.compose.ariaLabel' }).props.onClick();
    });
    expect(compose).toHaveBeenCalledWith('first');
    if (change === 'draft') await act(async () => text().onChange('new draft'));
    if (change === 'profile') act(() => useUIStore.getState().setSelectedProfileId('second'));
    await act(async () => {
      response.resolve({ text: 'composed', model_size: '0.6B' });
    });
    expect(text().value).toBe(
      change === 'unchanged' ? 'composed' : change === 'draft' ? 'new draft' : 'original',
    );
  } finally {
    act(() => renderer?.unmount());
    renderer = undefined;
    Object.assign(globalThis, { window: originalWindow, document: originalDocument });
    useUIStore.setState({ selectedProfileId, selectedEngine });
  }
});

test('generation on an unchanged connection retains request settings and tracks completion', async () => {
  spyOn(apiClient, 'getModelStatus').mockResolvedValue({ models: [] });
  const generate = spyOn(apiClient, 'generateSpeech').mockResolvedValue({
    id: 'new-generation',
  } as GenerationResponse);
  const { generation, onSuccess } = await mountGeneration();
  const { form, handleSubmit } = generation;
  await act(async () => {
    form.setValue('text', 'hello');
    form.setValue('engine', 'qwen');
    await form.handleSubmit((data) => handleSubmit(data, 'profile'))();
  });
  expect(generate).toHaveBeenCalledWith(
    expect.objectContaining({
      text: 'hello',
      profile_id: 'profile',
      model_size: '1.7B',
      engine: 'qwen',
      max_chunk_chars: 800,
    }),
  );
  expect(onSuccess).toHaveBeenCalledWith('new-generation');
  expect(form.getValues('text')).toBe('');
  expect(useGenerationStore.getState().pendingGenerationIds.has('new-generation')).toBe(true);
});

test('a delayed generation response preserves edits made to the next draft', async () => {
  spyOn(apiClient, 'getModelStatus').mockResolvedValue({ models: [] });
  const response = deferred<GenerationResponse>();
  const generate = spyOn(apiClient, 'generateSpeech').mockImplementation(() => response.promise);
  const { generation, onSuccess } = await mountGeneration();
  const { form, handleSubmit } = generation;
  let pending!: Promise<void>;
  await act(async () => {
    form.setValue('engine', 'qwen_custom_voice');
    form.setValue('text', 'First draft');
    form.setValue('instruct', 'Calm');
    pending = form.handleSubmit((data) => handleSubmit(data, 'profile'))();
  });
  expect(generate).toHaveBeenCalledWith(
    expect.objectContaining({ text: 'First draft', language: 'en', instruct: 'Calm' }),
  );

  await act(async () => {
    form.setValue('text', 'Segundo borrador');
    form.setValue('language', 'es');
    form.setValue('instruct', 'Alegre');
    response.resolve({ id: 'first' } as GenerationResponse);
    await pending;
  });
  expect(onSuccess).toHaveBeenCalledWith('first');
  expect(form.getValues()).toMatchObject({
    text: 'Segundo borrador',
    language: 'es',
    instruct: 'Alegre',
  });
});
