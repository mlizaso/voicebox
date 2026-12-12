import { afterEach, expect, mock, spyOn, test } from 'bun:test';
import { QueryClientProvider } from '@tanstack/react-query';
import { createElement } from 'react';
import { act, create, type ReactTestRenderer } from 'react-test-renderer';
import { StoryTrackEditor } from '../src/components/StoriesTab/StoryTrackEditor';
import type { StoryItemDetail } from '../src/lib/api/types';
import { useAudioRecording } from '../src/lib/hooks/useAudioRecording';
import { useCaptureRecordingSession } from '../src/lib/hooks/useCaptureRecordingSession';
import { useStoryPlayback } from '../src/lib/hooks/useStoryPlayback';
import { queryClient } from '../src/lib/queryClient';
import { PlatformProvider } from '../src/platform/PlatformContext';
import type { Platform } from '../src/platform/types';
import { useServerStore } from '../src/stores/serverStore';
import { useStoryStore } from '../src/stores/storyStore';

let renderer: ReactTestRenderer | undefined;
const originalWindow = globalThis.window;
const originalNavigator = globalThis.navigator;
const originalAudio = globalThis.Audio;
const originalContext = globalThis.AudioContext;
const originalFrame = globalThis.requestAnimationFrame;
const originalCancelFrame = globalThis.cancelAnimationFrame;
const originalMediaRecorder = globalThis.MediaRecorder;
const originalResizeObserver = globalThis.ResizeObserver;

afterEach(() => {
  act(() => renderer?.unmount());
  renderer = undefined;
  useStoryStore.getState().stop();
  Object.assign(globalThis, {
    window: originalWindow,
    Audio: originalAudio,
    AudioContext: originalContext,
    requestAnimationFrame: originalFrame,
    cancelAnimationFrame: originalCancelFrame,
    MediaRecorder: originalMediaRecorder,
    ResizeObserver: originalResizeObserver,
  });
  Object.defineProperty(globalThis, 'navigator', { value: originalNavigator, configurable: true });
});

test('the timeline adopts edited take lengths while paused and preserves an active playback schedule', () => {
  Object.assign(globalThis, {
    window: new EventTarget(),
    ResizeObserver: class {
      observe() {}
      disconnect() {}
    },
  });
  const timeline = Object.assign(new EventTarget(), {
    scrollLeft: 0,
    clientWidth: 0,
    getBoundingClientRect: () => ({ left: 0 }),
  });
  function editor(duration: number) {
    const clip = {
      id: 'clip',
      generation_id: 'generation',
      version_id: `take-${duration}`,
      duration,
      start_time_ms: 0,
      trim_start_ms: 0,
      trim_end_ms: 0,
      track: 0,
      text: 'A take',
      profile_name: 'Voice',
    } as StoryItemDetail;
    return (
      <QueryClientProvider client={queryClient}>
        <StoryTrackEditor storyId="story" items={[clip]} />
      </QueryClientProvider>
    );
  }
  act(() => {
    renderer = create(editor(2), {
      createNodeMock: ({ props }) =>
        props.className === 'overflow-auto relative' ? timeline : null,
    });
  });
  const click = (label: string, event = {}) => {
    renderer!.root
      .findAllByType('button')
      .find((button) => button.props['aria-label'] === label)!
      .props.onClick(event);
  };
  // With no measured viewport, the ruler uses 50 pixels per second after the 64px labels.
  act(() => click('Seek timeline', { clientX: 114 }));
  expect(useStoryStore.getState().currentTimeMs).toBe(1000);
  act(() => renderer!.update(editor(5)));
  expect(useStoryStore.getState().currentTimeMs).toBe(1000);
  act(() => click('Seek timeline', { clientX: 239 }));
  expect(useStoryStore.getState().currentTimeMs).toBe(3500);
  act(() => click('Play'));
  act(() => renderer!.update(editor(1)));
  expect(useStoryStore.getState().playbackItems?.[0].version_id).toBe('take-5');
  expect(useStoryStore.getState().currentTimeMs).toBe(3500);
  act(() => click('Pause'));
  expect(useStoryStore.getState().playbackItems?.[0].version_id).toBe('take-1');
  expect(useStoryStore.getState().currentTimeMs).toBe(1000);
  expect(useStoryStore.getState().totalDurationMs).toBe(1000);
});

test.each([
  'unmount',
  'stop',
])('mount does not open a microphone and late permission is released after %s', async (end) => {
  const createRecorder = mock(() => {});
  Object.assign(globalThis, {
    MediaRecorder: class {
      static isTypeSupported() {
        return true;
      }
      constructor() {
        createRecorder();
      }
      start() {}
    },
  });
  let resolvePermission: (stream: MediaStream) => void = () => {};
  const getUserMedia = mock(
    () =>
      new Promise<MediaStream>((resolve) => {
        resolvePermission = resolve;
      }),
  );
  Object.defineProperty(globalThis, 'navigator', {
    value: { mediaDevices: { getUserMedia } },
    configurable: true,
  });
  let recording!: ReturnType<typeof useAudioRecording>;
  function Recorder() {
    recording = useAudioRecording();
    return null;
  }
  const platform = { metadata: { isTauri: false } } as Platform;
  act(() => {
    renderer = create(
      <PlatformProvider platform={platform}>
        <Recorder />
      </PlatformProvider>,
    );
  });
  expect(getUserMedia).not.toHaveBeenCalled();
  const pending = recording.startRecording();
  await recording.startRecording();
  expect(getUserMedia).toHaveBeenCalledTimes(1);
  act(() => {
    if (end === 'unmount') {
      renderer?.unmount();
      renderer = undefined;
    } else {
      recording.stopRecording();
    }
  });
  const stop = mock(() => {});
  resolvePermission({ getTracks: () => [{ stop }] } as unknown as MediaStream);
  await pending;
  expect(createRecorder).not.toHaveBeenCalled();
  expect(stop).toHaveBeenCalledTimes(1);
});

function mockMicrophone() {
  let recorder!: FakeRecorder;
  class FakeRecorder {
    static isTypeSupported() {
      return true;
    }
    state = 'inactive';
    mimeType = 'audio/webm';
    onstop: (() => Promise<void>) | null = null;
    ondataavailable: ((event: { data: Blob }) => void) | null = null;
    constructor() {
      recorder = this;
    }
    start() {
      this.state = 'recording';
    }
    stop() {
      this.state = 'inactive';
    }
  }
  const trackStop = mock(() => {});
  const getUserMedia = mock(async () => ({ getTracks: () => [{ stop: trackStop }] }));
  Object.defineProperty(globalThis, 'navigator', {
    value: { mediaDevices: { getUserMedia } },
    configurable: true,
  });
  Object.assign(globalThis, {
    window: { setInterval, clearInterval, setTimeout, clearTimeout },
    MediaRecorder: FakeRecorder,
  });
  return {
    getUserMedia,
    trackStop,
    get recorder() {
      return recorder;
    },
  };
}

test('a browser stop ends only the current recording and its timer', async () => {
  const mic = mockMicrophone();
  const complete = mock(() => {});
  Object.assign(globalThis, {
    AudioContext: class {
      async close() {}
      async decodeAudioData() {
        return { numberOfChannels: 1, length: 1, sampleRate: 16000, getChannelData: () => [0] };
      }
    },
  });
  let recording!: ReturnType<typeof useAudioRecording>;
  function Recorder() {
    recording = useAudioRecording({ onRecordingComplete: complete });
    return null;
  }
  act(() => {
    renderer = create(
      <PlatformProvider platform={{ metadata: { isTauri: false } } as Platform}>
        <Recorder />
      </PlatformProvider>,
    );
  });
  const cleared = spyOn(globalThis, 'clearInterval');
  try {
    await act(async () => recording.startRecording());
    const first = mic.recorder;
    act(() => recording.stopRecording());
    await act(async () => recording.startRecording());
    // The previous recording's queued stop must not interrupt its replacement.
    await act(async () => first.onstop?.());
    expect(recording.isRecording).toBe(true);
    expect(cleared).toHaveBeenCalledTimes(1);

    // When input ends, the browser inactivates the recorder without a user stop.
    mic.recorder.state = 'inactive';
    mic.recorder.ondataavailable?.({ data: new Blob(['synthetic audio']) });
    await act(async () => mic.recorder.onstop?.());
    expect(recording.isRecording).toBe(false);
    expect(recording.audioStream).toBeNull();
    expect(cleared).toHaveBeenCalledTimes(2);
    expect(complete).toHaveBeenCalledTimes(2);
  } finally {
    cleared.mockRestore();
  }
});

test('a recording cannot upload to a connection selected after it began', async () => {
  const originalRecorder = globalThis.MediaRecorder;
  const originalFetch = globalThis.fetch;
  const originalDateNow = Date.now;
  let now = 1000;
  Date.now = () => now;
  queryClient.clear();
  useServerStore.setState({
    connectionId: 'recording-server',
    serverUrl: 'http://127.0.0.1:17493',
    remoteApiToken: '',
  });
  const mic = mockMicrophone();
  Object.assign(globalThis, {
    AudioContext: class {
      async close() {}
      async decodeAudioData() {
        throw new Error('Synthetic unsupported codec');
      }
    },
  });
  const request = mock(async () => new Response('{}'));
  globalThis.fetch = request as unknown as typeof fetch;
  let session!: ReturnType<typeof useCaptureRecordingSession>;
  function Capture() {
    session = useCaptureRecordingSession();
    return null;
  }
  const platform: Pick<Platform, 'metadata' | 'events'> = {
    metadata: { isTauri: false, getVersion: async () => 'test' },
    events: { emit: async () => {}, subscribe: () => () => {} },
  };
  try {
    await act(async () => {
      renderer = create(
        <QueryClientProvider client={queryClient}>
          <PlatformProvider platform={platform as Platform}>
            <Capture />
          </PlatformProvider>
        </QueryClientProvider>,
      );
    });
    await act(async () => {
      session.startRecording();
    });
    expect(mic.getUserMedia).toHaveBeenCalledTimes(1);
    useServerStore.getState().setServerUrl('https://new.example');
    useServerStore.getState().setRemoteApiToken('new-server-token');
    now = 2000;
    mic.recorder.ondataavailable?.({ data: new Blob(['synthetic audio']) });
    await act(async () => {
      session.stopRecording();
      await mic.recorder.onstop?.();
    });
    expect(request).not.toHaveBeenCalled();
    expect(session.errorMessage).toContain('Connection changed');
    expect(mic.trackStop).toHaveBeenCalledTimes(1);
  } finally {
    act(() => {
      renderer?.unmount();
      renderer = undefined;
    });
    globalThis.MediaRecorder = originalRecorder;
    globalThis.fetch = originalFetch;
    Date.now = originalDateNow;
    queryClient.clear();
  }
});

test('story playback streams only active clips and releases them on pause', async () => {
  useServerStore.setState({ serverUrl: 'http://127.0.0.1:17493', remoteApiToken: '' });
  const players: FakeAudio[] = [];
  const frames = new Map<number, FrameRequestCallback>();
  let nextFrame = 0;
  let now = 0;
  class FakeAudio {
    src = '';
    currentTime = 0;
    crossOrigin = '';
    preload = '';
    onloadedmetadata: (() => void) | null = null;
    onended: (() => void) | null = null;
    onerror: (() => void) | null = null;
    pause = mock(() => {});
    play = mock(async () => {});
    constructor() {
      players.push(this);
    }
    removeAttribute() {
      this.src = '';
    }
    load() {
      if (this.src) this.onloadedmetadata?.();
    }
  }
  const connection = () => ({ connect() {}, disconnect() {}, gain: { value: 1 } });
  class FakeContext {
    state = 'running';
    sampleRate = 48000;
    destination = {};
    get currentTime() {
      return now;
    }
    createGain = connection;
    createMediaElementSource = connection;
    close = async () => {
      this.state = 'closed';
    };
    decodeAudioData() {
      throw new Error('Must not buffer and decode a full story');
    }
  }
  Object.assign(globalThis, {
    Audio: FakeAudio,
    AudioContext: FakeContext,
    requestAnimationFrame: (callback: FrameRequestCallback) => {
      frames.set(++nextFrame, callback);
      return nextFrame;
    },
    cancelAnimationFrame: (id: number) => {
      frames.delete(id);
    },
  });
  const clips = Array.from({ length: 100 }, (_, index) => ({
    id: `clip-${index}`,
    generation_id: `generation-${index}`,
    duration: 3600,
    start_time_ms: index * 3600_000,
    trim_start_ms: 0,
    trim_end_ms: 0,
  })) as StoryItemDetail[];
  function Playback() {
    useStoryPlayback();
    return null;
  }
  act(() => {
    renderer = create(createElement(Playback));
  });
  expect(players).toHaveLength(0);
  await act(async () => useStoryStore.getState().play('story', clips));
  expect(players).toHaveLength(1);
  expect(players[0].src).toContain('generation-0');
  expect(players[0].play).toHaveBeenCalledTimes(1);
  now = 1;
  act(() => {
    const callbacks = [...frames.values()];
    frames.clear();
    callbacks.forEach((callback) => {
      callback(1000);
    });
  });
  expect(useStoryStore.getState().currentTimeMs).toBe(1000);
  await act(async () => useStoryStore.getState().seek(3600_000));
  expect(players[0].src).toBe('');
  expect(players.at(-1)?.src).toContain('generation-1');
  act(() => useStoryStore.getState().pause());
  expect(players.every((player) => player.src === '')).toBe(true);
});

test('leaving story playback invalidates its closed clock and explicitly resumes on the next mount', async () => {
  useServerStore.setState({ serverUrl: 'http://127.0.0.1:17493', remoteApiToken: '' });
  const players: FakeAudio[] = [];
  const frames = new Map<number, FrameRequestCallback>();
  let nextFrame = 0;
  let now = 50;
  class FakeAudio {
    src = '';
    currentTime = 0;
    onloadedmetadata: (() => void) | null = null;
    onended: (() => void) | null = null;
    onerror: (() => void) | null = null;
    pause = mock(() => {});
    play = mock(async () => {});
    constructor() {
      players.push(this);
    }
    removeAttribute() {
      this.src = '';
    }
    load() {
      if (this.src) this.onloadedmetadata?.();
    }
  }
  const connection = () => ({ connect() {}, disconnect() {}, gain: { value: 1 } });
  class FakeContext {
    state = 'running';
    sampleRate = 48000;
    destination = {};
    startedAt = now;
    get currentTime() {
      return now - this.startedAt;
    }
    createGain = connection;
    createMediaElementSource = connection;
    close = async () => {
      this.state = 'closed';
    };
  }
  Object.assign(globalThis, {
    Audio: FakeAudio,
    AudioContext: FakeContext,
    requestAnimationFrame: (callback: FrameRequestCallback) => {
      frames.set(++nextFrame, callback);
      return nextFrame;
    },
    cancelAnimationFrame: (id: number) => {
      frames.delete(id);
    },
  });
  const clips = [
    { id: 'clip', generation_id: 'generation', duration: 10, start_time_ms: 0 },
  ] as StoryItemDetail[];
  function Playback() {
    useStoryPlayback();
    return null;
  }
  function tick() {
    const callbacks = [...frames.values()];
    frames.clear();
    for (const callback of callbacks) callback(0);
  }
  act(() => {
    renderer = create(<Playback />);
  });
  await act(async () => useStoryStore.getState().play('story', clips));
  act(() => {
    now += 2;
    tick();
  });
  expect(useStoryStore.getState().currentTimeMs).toBe(2000);
  act(() => {
    renderer?.unmount();
    renderer = undefined;
  });
  expect(useStoryStore.getState().isPlaying).toBe(false);
  expect(useStoryStore.getState().playbackStartContextTime).toBeNull();
  expect(useStoryStore.getState().playbackStartStoryTime).toBeNull();
  expect(useStoryStore.getState().currentTimeMs).toBe(2000);
  expect(players[0].src).toBe('');
  act(() => {
    renderer = create(<Playback />);
  });
  expect(players).toHaveLength(1);
  await act(async () => useStoryStore.getState().play('story', clips));
  expect(players[1].currentTime).toBe(2);
  act(() => {
    now += 1;
    tick();
  });
  expect(useStoryStore.getState().currentTimeMs).toBe(3000);
});
