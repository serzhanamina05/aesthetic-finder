export type ImageItem = {
  id: string;
  caption: string;
  width: number;
  height: number;
  thumbnail: string;
  palette: string[];
  credit?: { name: string; url: string; license: string; licenseUrl: string };
};

export type ImageIndex = {
  model: string;
  dimension: number;
  ids: string[];
  items: ImageItem[];
  credit: { name: string; url: string };
};

export const siteBase = new URL(import.meta.env.BASE_URL, document.baseURI);

export function assetUrl(path: string): string {
  return new URL(path, siteBase).href;
}

let indexPromise: Promise<ImageIndex> | undefined;

export function loadIndex(): Promise<ImageIndex> {
  indexPromise ??= fetch(assetUrl("data/image_index.json"))
    .then(async (response): Promise<ImageIndex> => {
      if (!response.ok) throw new Error("The image index could not be loaded.");
      const index = (await response.json()) as ImageIndex;
      if (
        index.model !== "OpenAI CLIP ViT-B/32" ||
        index.dimension !== 512 ||
        !Array.isArray(index.ids) ||
        !Array.isArray(index.items) ||
        index.ids.length !== index.items.length ||
        index.items.some((item, i) => item.id !== index.ids[i])
      ) {
        throw new Error("The gallery index does not match the CLIP ViT-B/32 format.");
      }
      return index;
    })
    .catch((error: unknown) => {
      indexPromise = undefined;
      throw error;
    });
  return indexPromise;
}
