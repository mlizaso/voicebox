import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { apiClient } from '@/lib/api/client';
import type { HistoryQuery } from '@/lib/api/types';
import { usePlatform } from '@/platform/PlatformContext';

export function useHistory(query?: HistoryQuery) {
  return useQuery({
    queryKey: ['history', query],
    queryFn: () => apiClient.listHistory(query),
  });
}

export function usePaginatedHistory(limit: number) {
  return useInfiniteQuery({
    queryKey: ['history', 'pages', limit],
    initialPageParam: 0,
    queryFn: ({ pageParam }) => apiClient.listHistory({ limit, offset: pageParam }),
    getNextPageParam: (lastPage, _pages, offset) => {
      const nextOffset = offset + lastPage.items.length;
      return lastPage.items.length > 0 && nextOffset < lastPage.total ? nextOffset : undefined;
    },
  });
}

export function useGenerationDetail(generationId: string) {
  return useQuery({
    queryKey: ['history', generationId],
    queryFn: () => apiClient.getGeneration(generationId),
    enabled: !!generationId,
  });
}

export function useDeleteGeneration() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (generationId: string) => apiClient.deleteGeneration(generationId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['history'] });
    },
  });
}

export function useClearFailedGenerations() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: () => apiClient.clearFailedGenerations(),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['history'] });
    },
  });
}

export function useExportGeneration() {
  const platform = usePlatform();

  return useMutation({
    mutationFn: async ({ generationId, text }: { generationId: string; text: string }) => {
      // Create safe filename from text. Append a short id so exports of
      // similarly-worded generations don't collide on the same filename
      // (the first 30 chars are frequently identical).
      const safeText = text
        .substring(0, 30)
        .replace(/[^a-z0-9]/gi, '-')
        .toLowerCase();
      const filename = `generation-${safeText}-${generationId.substring(0, 8)}.voicebox.zip`;

      return platform.filesystem.saveResponse(
        filename,
        () => apiClient.exportGeneration(generationId),
        516 * 1024 * 1024,
        [
          {
            name: 'Voicebox Generation',
            extensions: ['zip'],
          },
        ],
      );
    },
  });
}

export function useExportGenerationAudio() {
  const platform = usePlatform();

  return useMutation({
    mutationFn: async ({ generationId, text }: { generationId: string; text: string }) => {
      // Create safe filename from text. Append a short id so exports of
      // similarly-worded generations don't collide on the same filename
      // (the first 30 chars are frequently identical).
      const safeText = text
        .substring(0, 30)
        .replace(/[^a-z0-9]/gi, '-')
        .toLowerCase();
      const filename = `${safeText}-${generationId.substring(0, 8)}.wav`;

      return platform.filesystem.saveResponse(
        filename,
        () => apiClient.exportGenerationAudio(generationId),
        44 + 24 * 60 * 60 * 192_000 * 2,
        [
          {
            name: 'Audio File',
            extensions: ['wav'],
          },
        ],
      );
    },
  });
}

export function useImportGeneration() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (file: File) => apiClient.importGeneration(file),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['history'] });
    },
  });
}
