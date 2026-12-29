"use client";

import { useEffect, useRef, useState } from "react";
import { diagramWithMaterials, promptWithTranscript } from "./transcript-prompts";
import type { Materials } from "./useProjectMaterials";
import { materialText } from "./project-materials-store";
import { usePromptCatalog, promptTabKey } from "./prompt-catalog";
import { useProjectMaterials, imageMaterialStore } from "./useProjectMaterials";
import { uploadSchemes, DiagramMaterialPanel, PackagePanel, TextMaterialPanel } from "./MaterialPanels";

type Props = {
  api?: string;
  projectId?: string;
  transcriptQuery?: string;
  defaultIncludeTranscript?: boolean;
  transcriptFormat?: "txt" | "docx";
  transcript?: string;
  transcriptLoading: boolean;
  onNotice: (message: string) => void;
};

export default function PromptTools({ transcript, transcriptLoading, onNotice, api = "http://127.0.0.1:8765/api", projectId,
  transcriptQuery = "", defaultIncludeTranscript = true, transcriptFormat = "txt" }: Props) {
  const catalog = usePromptCatalog(api);
  const [open, setOpen] = useState<string | null>(null);
  const [tabs, setTabs] = useState<Record<string, "prompt" | "saved">>({});
  const tab = tabs[promptTabKey(api, projectId, open || "")] || "prompt";
  function selectTab(id: string, value: "prompt" | "saved") {
    const key = promptTabKey(api, projectId, id);
    setTabs(current => ({ ...current, [key]: value }));
    try { localStorage.setItem(key, value); } catch { /* Keep in-memory preference if storage is unavailable. */ }
  }
  const store = useProjectMaterials(api, projectId);
  const flushMaterials = store.flush;
  const [copying, setCopying] = useState(false);
  const root = useRef<HTMLElement>(null);
  const closeTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const draggingFiles = useRef(false);
  const [receivingScheme, setReceivingScheme] = useState(false);
  const [uploadingImages, setUploadingImages] = useState(false);
  const alive = useRef(true);
  useEffect(() => { alive.current = true; return () => { alive.current = false; }; }, []);

  function cancelClose() {
    if (closeTimer.current) clearTimeout(closeTimer.current);
  }

  function close() { if (draggingFiles.current || uploadingImages) return; setOpen(null); void store.flush(); }
  function activate(id: string) {
    cancelClose();
    const key = promptTabKey(api, projectId, id);
    try { const saved = localStorage.getItem(key); if (saved === "prompt" || saved === "saved") setTabs(current => ({ ...current, [key]: saved })); } catch {}
    setOpen(id);
  }
  const saved = store.persisted;
  const questions = materialText(store.data, "questions");
  const hasMaterials = !!saved && (!!saved.summary.trim() || !!saved.minutes.trim() || !!saved.questions?.trim() || !!saved.answers?.trim() || saved.images.length > 0 || Object.values(saved.texts || {}).some(text => text.trim()));

  useEffect(() => { if (store.error) onNotice(store.error); }, [store.error, onNotice]);

  useEffect(() => {
    function outside(event: PointerEvent) {
      draggingFiles.current = false;
      setReceivingScheme(false);
      if (!draggingFiles.current && event.target instanceof Node && !root.current?.contains(event.target)) { setOpen(null); void flushMaterials(); }
    }
    function escape(event: KeyboardEvent) {
      if (event.key !== "Escape" || !open || document.querySelector(".scheme-viewer[open]")) return;
      draggingFiles.current = false;
      setReceivingScheme(false);
      event.preventDefault();
      if (root.current?.contains(document.activeElement)) {
        root.current.querySelector<HTMLButtonElement>(`[aria-controls="prompt-${open}"]`)?.focus();
      }
      setOpen(null); void flushMaterials();
    }
    const drag = (event: DragEvent) => { if (event.dataTransfer?.types.includes("Files")) { draggingFiles.current = true; cancelClose(); } };
    const endDrag = () => { draggingFiles.current = false; setReceivingScheme(false); };
    const leaveDrag = (event: DragEvent) => { if (event.clientX <= 0 || event.clientY <= 0 || event.clientX >= window.innerWidth || event.clientY >= window.innerHeight) endDrag(); };
    document.addEventListener("dragover", drag);
    document.addEventListener("drop", endDrag);
    document.addEventListener("dragend", endDrag);
    document.addEventListener("dragleave", leaveDrag);
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("dragover", drag);
      document.removeEventListener("drop", endDrag);
      document.removeEventListener("dragend", endDrag);
      document.removeEventListener("dragleave", leaveDrag);
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape);
      if (closeTimer.current) clearTimeout(closeTimer.current);
    };
  }, [open, flushMaterials]);

  async function copy(text: string, withTranscript: boolean, success?: string) {
    setCopying(true);
    try {
      let copied = false;
      if (navigator.clipboard?.writeText) {
        try {
          await Promise.race([
            navigator.clipboard.writeText(text),
            new Promise((_, reject) => setTimeout(() => reject(new Error("Clipboard timeout")), 1200)),
          ]);
          copied = true;
        } catch { /* Older browsers can still copy through a selected text field. */ }
      }
      if (!copied) {
        const area = document.createElement("textarea");
        area.value = text;
        area.readOnly = true;
        area.style.cssText = "position:fixed;opacity:0;pointer-events:none";
        document.body.appendChild(area);
        area.select();
        try { copied = document.execCommand("copy"); } finally { area.remove(); }
      }
      onNotice(copied
        ? success || (withTranscript ? "Промпт с текущей транскрибацией скопирован" : "Промпт скопирован")
        : "Браузер запретил доступ к буферу обмена");
    } catch {
      onNotice("Не удалось скопировать текст в буфер обмена");
    } finally { setCopying(false); }
  }

  if (!catalog.enabled) return null;
  return (
    <nav
      ref={root}
      className="prompt-tools"
      aria-label="Промпты для транскрибации"
      onMouseEnter={cancelClose}
      onMouseLeave={() => {
        cancelClose();
        closeTimer.current = setTimeout(() => {
          if (!document.hasFocus()) return;
          const focused = document.activeElement;
          const editing = root.current?.contains(focused) && (focused instanceof HTMLTextAreaElement || focused instanceof HTMLInputElement);
          if (!draggingFiles.current && !uploadingImages && !editing && !document.querySelector(".scheme-viewer[open]")) close();
        }, 900);
      }}
      onBlur={(event) => {
        // Temporarily disabled save/reorder buttons can lose focus to the body.
        // Only actual keyboard navigation out of the toolbar closes it here.
        if (!draggingFiles.current && !uploadingImages && event.relatedTarget instanceof Node && !event.currentTarget.contains(event.relatedTarget)) close();
      }}
    >
      {catalog.prompts.filter(prompt => prompt.enabled).map((prompt) => (
        <div className={`prompt-tool${prompt.type === "images" && open === prompt.id && receivingScheme ? " scheme-drag-target" : ""}`} key={prompt.id} onMouseEnter={() => activate(prompt.id)}
          onDragOver={event => {
            if (prompt.type !== "images" || !projectId || !event.dataTransfer.types.includes("Files")) return;
            event.preventDefault(); event.dataTransfer.dropEffect = "copy";
            draggingFiles.current = true; setReceivingScheme(true); cancelClose(); setOpen(prompt.id);
            selectTab(prompt.id, "saved");
          }} onDrop={event => {
            if (prompt.type !== "images" || !projectId || !event.dataTransfer.types.includes("Files")) return;
            event.preventDefault(); event.stopPropagation(); draggingFiles.current = false; setReceivingScheme(false); cancelClose();
            const files = Array.from(event.dataTransfer.files);
            setOpen(prompt.id); selectTab(prompt.id, "saved"); setUploadingImages(true);
            void uploadSchemes(imageMaterialStore(store, prompt.id), files).catch(reason => { if (alive.current) onNotice(reason.message); })
              .finally(() => { if (alive.current) setUploadingImages(false); });
          }}>
          <button
            type="button"
            className={`prompt-trigger${open === prompt.id ? " active" : ""}`}
            aria-expanded={open === prompt.id}
            aria-haspopup="dialog"
            aria-controls={`prompt-${prompt.id}`}
            onFocus={() => activate(prompt.id)}
            onClick={() => activate(prompt.id)}
          >
            {prompt.label}
            {projectId && saved && (prompt.type === "images" ? saved.images.some(image => (image.prompt_id || "diagram") === prompt.id) : !!materialText(saved, prompt.id).trim()) &&
              <span className="material-check" aria-label="Материал готов">✓</span>}
          </button>
          {open === prompt.id && (
            <div className="prompt-popover-wrap">
              <section className={`prompt-popover${tab === "saved" && projectId ? " material-popover" : ""}`} id={`prompt-${prompt.id}`} role="dialog" aria-label={prompt.title}>
                <strong className="prompt-title">{prompt.title}{prompt.type === "images" && uploadingImages ? " · Загружаю…" : ""}</strong>
                {projectId && <div className="material-tabs" role="tablist" aria-label="Содержимое раздела">
                  <button type="button" role="tab" aria-selected={tab === "prompt"} onClick={() => { void store.flush(); selectTab(prompt.id, "prompt"); }}>Промпт</button>
                  <button type="button" role="tab" aria-selected={tab === "saved"} onClick={() => selectTab(prompt.id, "saved")}>Сохранённое</button>
                </div>}
                {tab === "saved" && projectId ? (prompt.type === "images"
                  ? <DiagramMaterialPanel key={prompt.id} store={imageMaterialStore(store, prompt.id)} onNotice={onNotice} />
                  : <TextMaterialPanel key={`${prompt.id}:${store.data ? "loaded" : "loading"}`} kind={prompt.id} label={prompt.label} store={store} onNotice={onNotice} />)
                  : <>
                <div className="prompt-copy-actions">
                  <button type="button" disabled={copying} onClick={() => copy(prompt.text, false)}>
                    Скопировать промпт
                  </button>
                  {transcript !== undefined && (
                    <button
                      type="button"
                      disabled={copying || transcriptLoading || !transcript.trim() || (prompt.id === "answers" && !!projectId && !store.data)}
                      title={transcriptLoading ? "Готовлю текущий вариант текста…" : !transcript.trim() ? "В текущем виде нет текста для копирования" : prompt.id === "answers" && questions.trim() ? "Скопировать промпт, список вопросов и текущую транскрибацию" : "Добавить текст с текущими настройками просмотра"}
                      onClick={() => {
                        if (!transcriptLoading && transcript.trim()) {
                          const list = prompt.id === "answers" ? questions : "";
                          void copy(promptWithTranscript(prompt.text, transcript, list), true, list.trim() ? "Промпт, вопросы и транскрибация скопированы" : undefined);
                        }
                      }}
                    >
                      Промпт + транскрибация
                    </button>
                  )}
                  {prompt.type === "images" && projectId && store.data &&
                    (store.data.summary.trim() || store.data.minutes.trim() || store.data.answers?.trim() || Object.values(store.data.texts || {}).some(text => text.trim())) && <button type="button"
                      disabled={copying || store.busy || transcriptLoading}
                      title="Добавить резюме, протокол, ответы на вопросы и другие заполненные материалы. Если есть транскрибация, она тоже попадёт в промпт."
                      onClick={() => {
                        const text = transcript ?? "";
                        setCopying(true);
                        void (async () => {
                          try {
                            await store.ready();
                            const response = await fetch(store.base, { cache: "no-store" });
                            if (!response.ok) throw new Error("Не удалось получить сохранённые материалы");
                            const material = await response.json() as Materials;
                            const extra = [{ label: "Ответы на вопросы", text: material.answers || "" },
                              ...Object.entries(material.texts || {}).map(([id, text]) => ({ label: material.definitions?.[id]?.label || "Материал", text }))];
                            if (alive.current) await copy(diagramWithMaterials(prompt.text, text, material.summary, material.minutes, extra), true,
                              "Промпт для схемы со всеми материалами скопирован");
                          } catch (reason) {
                            if (alive.current) onNotice(reason instanceof Error ? reason.message : "Не удалось скопировать материалы");
                          } finally { if (alive.current) setCopying(false); }
                        })();
                      }}>Промпт + все материалы</button>}
                </div>
                <pre className="prompt-content" tabIndex={0}>{prompt.text}</pre>
                {prompt.id === "answers" && projectId && <label className="answer-questions">
                  Список вопросов
                  <textarea rows={3} value={questions} disabled={!store.data} maxLength={2000000}
                    placeholder="Оставьте поле пустым, чтобы ИИ выделил вопросы из разговора"
                    onChange={event => store.edit("questions", event.target.value)} onBlur={() => void store.flush()} />
                </label>}
                </>}
              </section>
            </div>
          )}
        </div>
      ))}
      {projectId && hasMaterials && <div className="prompt-tool" onMouseEnter={() => activate("package")}>
        <button type="button" className={`prompt-trigger${open === "package" ? " active" : ""}`} aria-label="Скачать пакет материалов"
          aria-expanded={open === "package"} aria-haspopup="dialog" aria-controls="prompt-package"
          onFocus={() => activate("package")} onClick={() => activate("package")}>↓</button>
        {open === "package" && <div className="prompt-popover-wrap"><section className="prompt-popover" id="prompt-package" role="dialog" aria-label="Скачать пакет материалов">
          <PackagePanel store={store} query={transcriptQuery} defaultInclude={defaultIncludeTranscript} transcriptFormat={transcriptFormat} onNotice={onNotice} />
        </section></div>}
      </div>}
    </nav>
  );
}
