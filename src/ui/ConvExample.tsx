import React, { useEffect, useMemo, useState } from 'react';
import { calculateConvLesson, initialConvSettings, inputPatterns, kernelPresets, makeFilters, makeInputChannels } from './convLesson';
import type { ConvLessonSettings, InputPattern, KernelPreset } from './convLesson';
import { TensorEditor } from './LayerLessonVisual';
import { parseLessonValue } from './layerLessons';
import ConvScan from './ConvScan';

type Setting = { key: keyof ConvLessonSettings; label: string; min: number; max: number };

const inputAndFilterSettings: Setting[] = [
  { key: 'inputHeight', label: 'Input height', min: 1, max: 16 },
  { key: 'inputWidth', label: 'Input width', min: 1, max: 16 },
  { key: 'inputChannels', label: 'Input channels', min: 1, max: 8 },
  { key: 'kernelHeight', label: 'Filter height', min: 1, max: 5 },
  { key: 'kernelWidth', label: 'Filter width', min: 1, max: 5 },
  { key: 'outputChannels', label: 'Output channels', min: 1, max: 8 },
];

const strideAndPaddingSettings: Setting[] = [
  { key: 'strideHeight', label: 'Stride height', min: 1, max: 4 },
  { key: 'strideWidth', label: 'Stride width', min: 1, max: 4 },
  { key: 'padTop', label: 'Pad top', min: 0, max: 4 },
  { key: 'padRight', label: 'Pad right', min: 0, max: 4 },
  { key: 'padBottom', label: 'Pad bottom', min: 0, max: 4 },
  { key: 'padLeft', label: 'Pad left', min: 0, max: 4 },
];

const initialScan = { written: 0, playing: false };
const defaultPattern: InputPattern = 'ring';
const defaultKernel: KernelPreset = 'top-edge';

function range(min: number, max: number) {
  return Array.from({ length: max - min + 1 }, (_, index) => min + index);
}

function CountSelect({ label, options, value, onChange }: {
  label: string; options: number[]; value: number; onChange: (value: number) => void;
}) {
  return <label className="lesson-select">
    <span>{label}</span>
    <select value={value} onChange={(event) => onChange(Number(event.target.value))}>
      {options.map((option) => <option key={option} value={option}>{option}</option>)}
    </select>
  </label>;
}

const workedSettings = { ...initialConvSettings, inputHeight: 5, inputWidth: 5 };
const scanPresets = [
  { stride: 1, pad: 0 },
  { stride: 2, pad: 0 },
  { stride: 1, pad: 1 },
];

export default function ConvExample({ workedExample = false }: { workedExample?: boolean }) {
  const defaults = workedExample ? workedSettings : initialConvSettings;
  const startingPattern = workedExample ? 'numbers' : defaultPattern;
  const [settings, setSettings] = useState(defaults);
  const [edits, setEdits] = useState<Record<string, string>>({});
  const [inputSelection, setInputSelection] = useState(1);
  const [outputSelection, setOutputSelection] = useState(1);
  const [filterSelection, setFilterSelection] = useState(1);
  const [position, setPosition] = useState<{ row: number; column: number } | null>(null);
  const [preview, setPreview] = useState<number | null>(null);
  const [scan, setScan] = useState(initialScan);
  const [pattern, setPattern] = useState<InputPattern>(startingPattern);
  const [kernel, setKernel] = useState<KernelPreset>(defaultKernel);
  const [delay, setDelay] = useState(230);
  const [editorOpen, setEditorOpen] = useState(false);

  const { inputChannels, outputChannels, groups } = settings;
  const inputChannel = Math.min(inputSelection, inputChannels);
  const outputChannel = Math.min(outputSelection, outputChannels);
  const inputPerGroup = inputChannels / groups;
  const outputPerGroup = outputChannels / groups;
  const group = Math.floor((outputChannel - 1) / outputPerGroup);
  const firstInput = group * inputPerGroup + 1;
  const lastInput = firstInput + inputPerGroup - 1;
  const filterChannel = Math.max(firstInput, Math.min(filterSelection, lastInput));

  const appliedKernel = settings.kernelHeight === 3 && settings.kernelWidth === 3 ? kernel : 'difference';
  const inputs = useMemo(() => makeInputChannels(settings, edits, pattern), [settings, edits, pattern]);
  const filters = useMemo(() => makeFilters(settings, edits, appliedKernel), [settings, edits, appliedKernel]);
  const result = useMemo(() => calculateConvLesson(settings, inputs, filters, outputChannel - 1), [settings, inputs, filters, outputChannel]);
  const total = result.output?.values.length ?? 0;

  useEffect(() => {
    if (!scan.playing) return;
    const timer = window.setInterval(() => {
      setScan((current) => current.playing ? {
        written: Math.min(current.written + 1, total), playing: current.written + 1 < total,
      } : current);
    }, delay);
    return () => window.clearInterval(timer);
  }, [scan.playing, delay, total]);

  const rewind = () => {
    setScan(initialScan);
    setPreview(null);
  };

  const step = () => {
    setPosition(null);
    setPreview(null);
    setScan((current) => ({ written: Math.min(current.written + 1, total), playing: false }));
  };

  const togglePlay = () => {
    setPosition(null);
    setPreview(null);
    setScan((current) => {
      if (current.playing) return { ...current, playing: false };
      const written = current.written === total ? 1 : current.written + 1;
      return { written, playing: written < total };
    });
  };

  const inspect = (index: number) => {
    if (!result.shape) return;
    setScan((current) => ({ ...current, playing: false }));
    setPreview(null);
    setPosition({ row: Math.floor(index / result.shape.width), column: index % result.shape.width });
  };

  const updateSetting = (key: keyof ConvLessonSettings, value: number) => {
    rewind();
    setSettings((current) => {
      const next = { ...current, [key]: value };
      if (next.inputChannels % next.groups !== 0 || next.outputChannels % next.groups !== 0) next.groups = 1;
      return next;
    });
  };
  const edit = (id: string, value: string) => {
    rewind();
    setEdits((current) => ({ ...current, [id]: value }));
  };
  const selectOutputChannel = (value: number) => {
    rewind();
    setOutputSelection(value);
  };
  const loadPattern = (value: InputPattern) => {
    rewind();
    setPosition(null);
    setPattern(value);
    setEdits((current) => Object.fromEntries(Object.entries(current).filter(([id]) => !id.startsWith('input-'))));
  };
  const loadKernel = (value: KernelPreset) => {
    rewind();
    setPosition(null);
    setKernel(value);
    if (value !== 'difference') setSettings((current) => ({ ...current, kernelHeight: 3, kernelWidth: 3 }));
    setEdits((current) => Object.fromEntries(Object.entries(current).filter(([id]) => !id.startsWith('filter-'))));
  };
  const reset = () => {
    rewind();
    setSettings(defaults);
    setEdits({});
    setInputSelection(1);
    setOutputSelection(1);
    setFilterSelection(1);
    setPosition(null);
    setPattern(startingPattern);
    setKernel(defaultKernel);
  };
  const renderSetting = ({ key, label, min, max }: Setting) => <CountSelect
    key={key} label={label} options={range(min, max)} value={settings[key]} onChange={(value) => updateSetting(key, value)}
  />;

  const input = inputs[inputChannel - 1];
  const filter = filters[outputChannel - 1][filterChannel - firstInput];
  const outputWidth = result.shape?.width ?? 1;
  const pinnedIndex = position && result.shape
    ? Math.min(position.row, result.shape.height - 1) * outputWidth + Math.min(position.column, outputWidth - 1)
    : null;
  const activeIndex = preview ?? pinnedIndex ?? Math.max(0, scan.written - 1);
  const row = Math.floor(activeIndex / outputWidth);
  const column = activeIndex % outputWidth;
  const inspection = result.inspect?.(row, column);

  return <section className="conv-scan" aria-labelledby="conv-scan-title">
    <div className="lesson-section-heading">
      <h2 id="conv-scan-title">Sliding window</h2>
      <button className="graph-action" type="button" aria-expanded={editorOpen} aria-controls="conv-editor" onClick={() => setEditorOpen((open) => !open)}>
        {editorOpen ? 'Hide tensors and settings' : 'Edit tensors and settings'}
      </button>
    </div>
    {workedExample && <div className="worked-scan-controls">
      <div className="conv-scan-actions" role="group" aria-label="Stride and padding presets">
        {scanPresets.map(({ stride, pad }) => {
          const selected = settings.strideHeight === stride && settings.strideWidth === stride &&
            [settings.padTop, settings.padBottom, settings.padLeft, settings.padRight].every((value) => value === pad);
          return <button key={`${stride}-${pad}`} type="button" aria-pressed={selected}
            className={`button ${selected ? 'button-primary' : 'button-outline'}`}
            onClick={() => {
              rewind();
              setPosition(null);
              setSettings((current) => ({ ...current, strideHeight: stride, strideWidth: stride,
                padTop: pad, padBottom: pad, padLeft: pad, padRight: pad }));
            }}>Stride {stride} · Padding {pad}</button>;
        })}
      </div>
      <p className="lesson-hint">Stride sets the distance between windows. Padding adds zeros around the input.
        {result.shape && <> This filter fits in {result.shape.height} rows and {result.shape.width} columns,
          giving a <strong>{result.shape.height} × {result.shape.width}</strong> output per channel.</>}</p>
    </div>}
    <div className="conv-scan-toolbar">
      <div className="conv-scan-options">
        <label className="lesson-select">
          <span>Input pattern</span>
          <select value={pattern} onChange={(event) => loadPattern(event.target.value as InputPattern)}>
            {inputPatterns.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
          </select>
        </label>
        <label className="lesson-select">
          <span>Filter preset</span>
          <select value={appliedKernel} onChange={(event) => loadKernel(event.target.value as KernelPreset)}>
            {kernelPresets.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
          </select>
        </label>
        {outputChannels > 1 && <CountSelect label="Scan output channel" options={range(1, outputChannels)} value={outputChannel} onChange={selectOutputChannel} />}
        {inputPerGroup > 1 && <CountSelect label="Window input channel" options={range(firstInput, lastInput)} value={filterChannel} onChange={setFilterSelection} />}
        <label className="lesson-select">
          <span>Speed</span>
          <select value={delay} onChange={(event) => setDelay(Number(event.target.value))}>
            <option value={600}>Slow</option><option value={230}>Normal</option><option value={80}>Fast</option>
          </select>
        </label>
      </div>
      <div className="conv-scan-actions">
        <button className="button button-primary" type="button" disabled={!total} onClick={togglePlay}>
          {scan.playing ? 'Pause' : total > 0 && scan.written === total ? 'Replay' : 'Play'}
        </button>
        <button className="button button-outline" type="button" disabled={!total || scan.playing || scan.written === total} onClick={step}>Step</button>
        <button className="button button-outline" type="button" disabled={!total} onClick={() => {
          rewind();
          setPosition(null);
        }}>Restart</button>
      </div>
    </div>
    <section className="lesson-configuration" id="conv-editor" aria-label="Convolution settings" hidden={!editorOpen}>
      {editorOpen && <>
        <div className="lesson-section-heading">
          <h3>Convolution settings</h3>
          <button className="graph-action" type="button" onClick={reset}>Reset example</button>
        </div>
        <div className="lesson-setting-groups">
          <div className="lesson-setting-fields">{inputAndFilterSettings.map(renderSetting)}</div>
          <div className="lesson-setting-fields">
            <CountSelect
              label="Groups"
              options={range(1, Math.min(inputChannels, outputChannels)).filter((count) => inputChannels % count === 0 && outputChannels % count === 0)}
              value={groups}
              onChange={(value) => updateSetting('groups', value)}
            />
            {strideAndPaddingSettings.map(renderSetting)}
          </div>
        </div>
        <p className="lesson-hint">Groups divide both channel counts. Each filter uses {inputPerGroup} input {inputPerGroup === 1 ? 'channel' : 'channels'} from its group.</p>
        <div className="conv-editors">
          <div className="lesson-channel-controls">
            <CountSelect label="Input channel to edit" options={range(1, inputChannels)} value={inputChannel} onChange={setInputSelection} />
            <CountSelect label="Output channel" options={range(1, outputChannels)} value={outputChannel} onChange={selectOutputChannel} />
            <CountSelect label="Filter input channel" options={range(firstInput, lastInput)} value={filterChannel} onChange={setFilterSelection} />
          </div>
          <div className="lesson-input-editors">
            <TensorEditor label={`Input channel ${inputChannel}`} columns={settings.inputWidth} values={input.map((cell) => cell.text)} onChange={(index, value) => edit(input[index].id, value)} />
            <TensorEditor label={`Filter ${outputChannel}, input channel ${filterChannel}`} columns={settings.kernelWidth} values={filter.map((cell) => cell.text)} onChange={(index, value) => edit(filter[index].id, value)} />
          </div>
        </div>
      </>}
    </section>
    {result.output && inspection ? <>
      <ConvScan
        settings={settings}
        inspection={inspection}
        input={inputs[filterChannel - 1].map(({ text }) => parseLessonValue(text))}
        inputChannel={filterChannel}
        output={result.output}
        outputChannel={outputChannel}
        activeIndex={activeIndex}
        written={scan.written}
        onInspect={inspect}
        onPreview={(index) => { if (!scan.playing) setPreview(index); }}
      />
      <div className="conv-scan-progress">
        <progress max={total} value={scan.written} aria-label="Output cells written" />
        <span aria-live={scan.playing ? 'off' : 'polite'}>{scan.written} of {total} output cells</span>
      </div>
    </> : <p className="lesson-error" role="status">{result.error}</p>}
  </section>;
}
