import { useEffect, useRef } from "react";
import { assetUrl } from "./gallery-data";
import type { ImageIndex, ImageItem } from "./gallery-data";

export function Credit({ credit }: { credit: ImageIndex["credit"] }) {
  return <a href={credit.url} target="_blank" rel="noreferrer">{credit.name}</a>;
}

export function Photo({ item, eager = false }: { item: ImageItem; eager?: boolean }) {
  return (
    <img
      src={assetUrl(item.thumbnail)}
      alt={item.caption}
      width={item.width}
      height={item.height}
      loading={eager ? "eager" : "lazy"}
      decoding="async"
    />
  );
}

export function Swatch({ color }: { color: string }) {
  return <span className="swatch" style={{ backgroundColor: color }} aria-hidden="true" />;
}

type DetailProps = {
  item: ImageItem;
  credit: ImageIndex["credit"];
  colors: string[];
  related: ImageItem[] | undefined;
  error?: string;
  onClose: () => void;
  onChooseColor: (color: string) => void;
  onOpen: (id: string) => void;
};

export default function ImageDetail({ item, credit, colors, related, error, onClose, onChooseColor, onOpen }: DetailProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);

  useEffect(() => {
    if (dialog.current) dialog.current.scrollTop = 0;
    closeButton.current?.focus();
  }, [item.id]);

  return (
    <dialog
      ref={dialog}
      className="detail"
      aria-labelledby="detail-title"
      onCancel={(event) => { event.preventDefault(); onClose(); }}
      onClick={(event) => { if (event.target === event.currentTarget) onClose(); }}
    >
      <div className="detail-body">
        <div className="detail-header">
          <h2 id="detail-title">Image details</h2>
          <button ref={closeButton} type="button" className="quiet-button" onClick={onClose}>Close</button>
        </div>
        <div className="detail-layout">
          <div className="detail-photo"><Photo item={item} eager /></div>
          <div className="detail-caption">
            <p>{item.caption}</p>
            <p className="credit">Source <Credit credit={credit} /></p>
            {item.credit && (
              <p className="credit">
                <a href={item.credit.licenseUrl} target="_blank" rel="noreferrer">{item.credit.license}</a>
                {" · Resized WebP thumbnail"}
              </p>
            )}
            {item.palette.length > 0 && (
              <div className="palette-block">
                <h3>Palette</h3>
                <div className="swatches">
                  {[...new Set(item.palette)].map((color) => (
                    <button
                      type="button"
                      key={color}
                      className="palette-choice"
                      aria-label={`${colors.includes(color) ? "Remove" : "Boost"} colour ${color}`}
                      aria-pressed={colors.includes(color)}
                      onClick={() => onChooseColor(color)}
                    >
                      <Swatch color={color} />
                      <span>{color}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
        <section aria-labelledby="related-title" className="related">
          <h3 id="related-title">More like this</h3>
          {error && <p role="status">{error}</p>}
          {!error && !related && <p role="status">Finding similar images…</p>}
          {related?.length === 0 && <p>There are no other images in this index.</p>}
          <div className="related-grid">
            {related?.map((photo) => (
              <button
                type="button"
                className="image-button related-button"
                key={photo.id}
                onClick={() => onOpen(photo.id)}
              >
                <Photo item={photo} />
              </button>
            ))}
          </div>
        </section>
      </div>
    </dialog>
  );
}
