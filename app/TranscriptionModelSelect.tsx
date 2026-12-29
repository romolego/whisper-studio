export const transcriptionModelLabels = {
  studio: "Whisper Turbo",
  "large-v3": "Whisper large-v3",
  "gigaam-v4-ctc": "GigaAM v4 CTC",
  "gigaam-v4-rnnt": "GigaAM v4 RNN-T",
} as const;

export type TranscriptionModel = keyof typeof transcriptionModelLabels;

const modelDescriptions: Record<TranscriptionModel, string> = {
  studio: "Штатная модель студии. Поддерживает режимы «Быстро» и «Точно».",
  "large-v3": "Полная модель Whisper. Требует больше времени и памяти.",
  "gigaam-v4-ctc": "Быстрее в нашем тесте. Русский и английский, с таймкодами слов.",
  "gigaam-v4-rnnt": "Немного точнее на русских тестах Сбера. Русский и английский, с таймкодами слов.",
};

export function isGigaAM(model?: TranscriptionModel) {
  return model === "gigaam-v4-ctc" || model === "gigaam-v4-rnnt";
}

export function TranscriptionModelSelect({
  value,
  onChange,
  unavailable,
  disabled = false,
  label = "Модель распознавания",
}: {
  value: TranscriptionModel;
  onChange: (model: TranscriptionModel) => void;
  unavailable: (model: TranscriptionModel) => boolean;
  disabled?: boolean;
  label?: string;
}) {
  // Полная Whisper уже встречается в старых заданиях, но ставится отдельно.
  const choices = (Object.keys(transcriptionModelLabels) as TranscriptionModel[]).filter(
    (model) => model !== "large-v3" || value === "large-v3",
  );
  return (
    <select
      aria-label={label}
      value={value}
      disabled={disabled}
      title={modelDescriptions[value]}
      onChange={(event) => onChange(event.target.value as TranscriptionModel)}
    >
      {choices.map((model) => (
        <option key={model} value={model} disabled={unavailable(model)}>
          {transcriptionModelLabels[model]}
          {unavailable(model) ? " · не установлена" : ""}
        </option>
      ))}
    </select>
  );
}
