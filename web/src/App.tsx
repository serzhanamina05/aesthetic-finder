import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { assetUrl, loadIndex } from "./gallery-data";
import type { ImageIndex } from "./gallery-data";
import type { SearchReply, SearchRequest } from "./search-protocol";
import ImageDetail, { Credit, Photo, Swatch } from "./ImageDetail";
import Evaluation from "./Evaluation";
import { normalizeQuery } from "./query";
import "./styles.css";

const PAGE_SIZE = 60;
const PRESETS = [
  "Foggy morning, muted green",
  "Neon city at night",
  "Soft pink sunsets",
  "Sunlit linen",
  "Rainy streets",
  "Golden-hour desert",
  "Dark woodland",
  "Turquoise coast",
];

function readRoute() {
  const [path, params] = window.location.hash.slice(1).split("?", 2);
  const query = path === "/" ? normalizeQuery(new URLSearchParams(params).get("q") ?? "") : "";
  return { evaluation: path === "/evaluation", query };
}

type Result = {
  status: "loading" | "encoding" | "done" | "error";
  percent?: number;
  rows?: number[];
  message?: string;
};
type Job = SearchRequest extends infer Request
  ? Request extends SearchRequest ? Omit<Request, "requestId"> : never
  : never;

export default function App() {
  const [{ evaluation, query }, setRoute] = useState(readRoute);
  const [input, setInput] = useState(query);
  const [index, setIndex] = useState<ImageIndex>();
  const [galleryError, setGalleryError] = useState("");
  const [galleryAttempt, setGalleryAttempt] = useState(0);
  const [browseCount, setBrowseCount] = useState(PAGE_SIZE);
  const [attempt, setAttempt] = useState(0);
  const [search, setSearch] = useState<Result>();
  const [modelReady, setModelReady] = useState(false);
  const [selected, setSelected] = useState<string>();
  const [neighbors, setNeighbors] = useState<Result>();
  const [colors, setColors] = useState<string[]>([]);
  const [online, setOnline] = useState(navigator.onLine);
  const opener = useRef<HTMLButtonElement | null>(null);
  const searchInput = useRef<HTMLInputElement>(null);
  const workerRef = useRef<Worker | null>(null);
  const requestCounter = useRef(0);
  const sentPalettes = useRef(false);
  const isSearch = Boolean(query || colors.length);
  const selectedRow = selected && index ? index.ids.indexOf(selected) : -1;
  const detail = index?.items[selectedRow];

  useEffect(() => {
    if (!window.location.hash) window.history.replaceState(null, "", "#/");
    function syncRoute() {
      const next = readRoute();
      setRoute(next);
      setInput(next.query);
      setSelected(undefined);
    }
    window.addEventListener("hashchange", syncRoute);
    return () => window.removeEventListener("hashchange", syncRoute);
  }, []);

  useEffect(() => {
    const update = () => setOnline(navigator.onLine);
    window.addEventListener("online", update);
    window.addEventListener("offline", update);
    return () => {
      window.removeEventListener("online", update);
      window.removeEventListener("offline", update);
    };
  }, []);

  useEffect(() => {
    if (evaluation) return;
    let active = true;
    setGalleryError("");
    loadIndex().then(
      (next) => { if (active) setIndex(next); },
      (error: unknown) => {
        if (active) setGalleryError(error instanceof Error ? error.message : "The gallery could not load.");
      },
    );
    return () => { active = false; };
  }, [evaluation, galleryAttempt]);

  useEffect(() => () => {
    workerRef.current?.terminate();
    workerRef.current = null;
    sentPalettes.current = false;
  }, []);

  const runJob = useCallback((job: Job, handle: (reply: SearchReply) => void) => {
    const requestId = ++requestCounter.current;
    workerRef.current ??= new Worker(new URL("./search.worker.ts", import.meta.url), { type: "module" });
    const worker = workerRef.current;
    function receive(event: MessageEvent<SearchReply>) {
      if (event.data.requestId === requestId) handle(event.data);
    }
    function failed() {
      worker.terminate();
      workerRef.current = null;
      sentPalettes.current = false;
      setModelReady(false);
      handle({ requestId, type: "error", message: "The search worker stopped. Please try again." });
    }
    worker.addEventListener("message", receive);
    worker.addEventListener("error", failed);
    worker.postMessage({ ...job, requestId });
    return () => {
      worker.removeEventListener("message", receive);
      worker.removeEventListener("error", failed);
    };
  }, []);

  useEffect(() => {
    if (evaluation || !index?.items.length || !isSearch) return;
    setSearch({ status: "loading" });
    const palettes = colors.length && !sentPalettes.current
      ? index.items.map((item) => item.palette)
      : undefined;
    const cleanup = runJob({
      kind: "search", query, colors, palettes,
      embeddingsUrl: assetUrl("data/image_embeddings.bin"),
      dimension: index.dimension, count: index.ids.length,
    }, (reply) => {
      switch (reply.type) {
        case "phase":
          if (reply.phase === "encoding") setModelReady(true);
          setSearch({ status: reply.phase });
          break;
        case "progress": setSearch({ status: "loading", percent: reply.percent }); break;
        case "results": setSearch({ status: "done", rows: reply.rows }); break;
        case "error": setSearch({ status: "error", message: reply.message });
      }
    });
    if (palettes) sentPalettes.current = true;
    return cleanup;
  }, [index, evaluation, isSearch, query, colors, attempt, runJob]);

  useEffect(() => {
    if (evaluation || !index || selectedRow < 0) return;
    setNeighbors(undefined);
    return runJob({
      kind: "related", row: selectedRow,
      embeddingsUrl: assetUrl("data/image_embeddings.bin"),
      dimension: index.dimension, count: index.ids.length,
    }, (reply) => {
      if (reply.type === "results") setNeighbors({ status: "done", rows: reply.rows });
      if (reply.type === "error") setNeighbors({ status: "error", message: reply.message });
    });
  }, [index, evaluation, selectedRow, runJob]);

  function navigate(next: string) {
    setInput(next);
    const hash = next ? "#/?" + new URLSearchParams({ q: next }).toString() : "#/";
    if (window.location.hash === hash) {
      if (next) setAttempt((current) => current + 1);
    } else {
      window.location.hash = hash;
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    navigate(normalizeQuery(input));
  }

  function closeDetail(focusSearch = false) {
    setSelected(undefined);
    requestAnimationFrame(() => {
      if (!focusSearch && opener.current?.isConnected) opener.current.focus();
      else searchInput.current?.focus();
    });
  }

  function toggleColor(color: string) {
    setColors((current) => current.includes(color) ? current.filter((value) => value !== color) : [...current, color]);
    if (selected) closeDetail(true);
  }

  function openDetail(id: string) {
    if (id !== selected) setNeighbors(undefined);
    setSelected(id);
  }

  const loading = Boolean(index?.items.length && isSearch && (!search || ["loading", "encoding"].includes(search.status)));
  const items = isSearch
    ? search?.rows?.flatMap((row) => index?.items[row] ? [index.items[row]] : []) ?? []
    : index?.items.slice(0, browseCount) ?? [];
  const related = neighbors?.rows?.flatMap((row) => index?.items[row] ? [index.items[row]] : []);
  let status = "";
  if (!index && !galleryError) status = "Loading gallery…";
  else if (loading) {
    if (!query || search?.status === "encoding" || modelReady) status = "Finding images…";
    else status = "Loading the text model…";
  } else if (isSearch && search?.status === "done" && items.length) {
    status = query ? `${items.length} results for “${query}”` : `${items.length} palette matches`;
  } else if (!isSearch && index?.items.length) {
    status = `Showing ${items.length} of ${index.items.length} photos`;
  }

  return (
    <>
      <header className="topbar">
        <div className="shell controls">
          <a className="wordmark" href="#/" onClick={() => setInput("")}>Aesthetic Finder</a>
          <nav aria-label="Pages">
            <a href="#/" aria-current={!evaluation ? "page" : undefined}>Gallery</a>
            <a href="#/evaluation" aria-current={evaluation ? "page" : undefined}>Evaluation</a>
          </nav>
        </div>
        {!evaluation && (
          <div className="shell search-area">
            <form role="search" className="search" onSubmit={submit}>
              <label className="sr-only" htmlFor="vibe">Describe an aesthetic</label>
              <input
                ref={searchInput} id="vibe" type="search" value={input} maxLength={500}
                autoComplete="off" placeholder="foggy morning, muted green"
                onChange={(event) => setInput(event.target.value)}
                aria-describedby="network-note"
              />
              <button type="submit" disabled={!normalizeQuery(input) && !query}>Search</button>
            </form>
            <div className="presets" role="group" aria-label="Preset vibes">
              {PRESETS.map((preset) => (
                <button type="button" className="chip" key={preset} aria-pressed={query === preset}
                  onClick={() => navigate(preset)}>{preset}</button>
              ))}
            </div>
            <p id="network-note" className="network-note">
              {!online ? "You appear to be offline. Uncached images and model files need a connection."
                : !modelReady ? "First uncached text search needs a connection and downloads about 100 MB."
                : "Search runs on this device. Uncached images and model files need a connection."}
            </p>
          </div>
        )}
      </header>
      {evaluation ? <Evaluation /> : (
        <main className="shell content">
          {colors.length > 0 && (
            <div className="applied" role="group" aria-label="Applied palette colours">
              <span>Palette boost</span>
              {colors.map((color) => (
                <button className="chip" type="button" key={color} onClick={() => toggleColor(color)}
                  aria-label={`Remove palette colour ${color}`}><Swatch color={color} />{color} <span aria-hidden="true">×</span></button>
              ))}
              <button className="quiet-button" type="button" onClick={() => setColors([])}>Clear colours</button>
            </div>
          )}
          <div className="feedback">
            <p role="status">{status}</p>
            {loading && (
              <progress aria-label={!query || modelReady ? "Searching images" : "Text model download"} max={100}
                value={search?.status === "loading" ? search.percent : undefined} />
            )}
          </div>
          {galleryError && (
            <div className="state" role="alert">
              <h2>Gallery unavailable</h2><p>{galleryError}</p>
              <button className="quiet-button" type="button" onClick={() => setGalleryAttempt((n) => n + 1)}>Retry gallery</button>
            </div>
          )}
          {isSearch && search?.status === "error" && (
            <div className="state" role="alert">
              <h2>Search unavailable</h2><p>{search.message}</p>
              <button className="quiet-button" type="button" onClick={() => setAttempt((n) => n + 1)}>Retry search</button>
            </div>
          )}
          {index && (!index.items.length || (isSearch && search?.status === "done" && !items.length)) && (
            <div className="state">
              <h2>{index.items.length ? "No matches" : "No images yet"}</h2>
              <p>{index.items.length ? "Try another vibe or clear the palette colours." : "The gallery index is empty."}</p>
            </div>
          )}
          {index && items.length > 0 && (
            <section className="masonry" aria-label={isSearch ? "Search results" : "Image gallery"}>
              {items.map((item) => (
                <figure className="tile" key={item.id}>
                  <button type="button" className="image-button"
                    onClick={(event) => { opener.current = event.currentTarget; openDetail(item.id); }}>
                    <Photo item={item} />
                  </button>
                  <figcaption><Credit credit={item.credit ?? index.credit} /></figcaption>
                </figure>
              ))}
            </section>
          )}
          {!isSearch && index && browseCount < index.items.length && (
            <button className="more" type="button" onClick={() => setBrowseCount((count) => count + PAGE_SIZE)}>
              Show more images
            </button>
          )}
          {index && detail && (
            <ImageDetail item={detail} credit={detail.credit ?? index.credit} colors={colors} related={related} error={neighbors?.message}
              onClose={() => closeDetail()} onChooseColor={toggleColor} onOpen={openDetail} />
          )}
        </main>
      )}
    </>
  );
}
