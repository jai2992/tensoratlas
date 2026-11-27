import React, { useEffect, useMemo, useState } from 'react';
import ActivationPlot from './ActivationPlot';
import ConvExample from './ConvExample';
import { TensorEditor, TensorGrid } from './LayerLessonVisual';
import { formatLessonValue, getLayerLesson, parseLessonValue } from './layerLessons';
import type { TensorLesson } from './layerLessons';

export default function LayerExamplePage({ operation, onBack }: { operation: string; onBack: () => void }) {
  const lesson = getLayerLesson(operation);
  useEffect(() => {
    document.title = `${lesson ? `${operation} simulation` : 'Simulation unavailable'} · Tensor Atlas`;
  }, [lesson, operation]);

  return <>
    <header className="topbar example-topbar">
      <button className="example-back" onClick={onBack}>← Back to model explorer</button>
    </header>
    <main className="example-page">
      {lesson?.kind === 'conv' ? <ConvExample /> : lesson
        ? <TensorSimulation operation={operation} lesson={lesson} />
        : <h1>Simulation unavailable</h1>}
    </main>
  </>;
}

function TensorSimulation({ operation, lesson }: { operation: string; lesson: TensorLesson }) {
  const defaults = () => lesson.inputs.map((tensor) => tensor.values.map(String));
  const [editable, setEditable] = useState(defaults);
  const [editing, setEditing] = useState(false);
  const [delay, setDelay] = useState(550);
  const [written, setWritten] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [inspected, setInspected] = useState<number | null>(null);

  const simulation = useMemo(() => {
    const inputs = editable.map((tensor) => tensor.map(parseLessonValue));
    if (inputs.some((tensor) => tensor.some((value) => !Number.isFinite(value)))) return null;
    return { inputs, ...lesson.calculate(inputs) };
  }, [editable, lesson]);

  const total = simulation?.frames.length ?? 0;
  const active = inspected ?? Math.max(0, written - 1);
  const frame = simulation?.frames[active];
  const outputOffsets = [0];
  for (const output of simulation?.outputs ?? []) {
    outputOffsets.push(outputOffsets[outputOffsets.length - 1] + output.values.length);
  }
  const value = simulation?.outputs.flatMap((output) => output.values)[active];

  useEffect(() => {
    if (!playing || written >= total) return;
    const timer = window.setTimeout(() => {
      const next = written + 1;
      setWritten(next);
      if (next === total) setPlaying(false);
    }, delay);
    return () => window.clearTimeout(timer);
  }, [playing, written, total, delay]);

  const rewind = () => {
    setPlaying(false);
    setWritten(0);
    setInspected(null);
  };

  const step = () => {
    setInspected(null);
    setWritten(written + 1);
  };

  const togglePlay = () => {
    if (playing) {
      setPlaying(false);
      return;
    }
    const next = written === total ? 1 : written + 1;
    setInspected(null);
    setWritten(next);
    setPlaying(next < total);
  };

  return <section className="conv-scan tensor-simulation" aria-labelledby="tensor-simulation-title">
    <div className="lesson-section-heading">
      <h2 id="tensor-simulation-title">{operation} simulation</h2>
      <button className="graph-action" type="button" aria-expanded={editing} aria-controls="tensor-editors" onClick={() => setEditing(!editing)}>
        {editing ? 'Hide tensor editor' : 'Edit tensors'}
      </button>
    </div>
    <div className="conv-scan-toolbar">
      <div className="conv-scan-options">
        <label className="lesson-select">
          <span>Speed</span>
          <select value={delay} onChange={(event) => setDelay(Number(event.target.value))}>
            <option value={1000}>Slow</option><option value={550}>Normal</option><option value={180}>Fast</option>
          </select>
        </label>
        {lesson.setup && <span className="simulation-setup">{lesson.setup}</span>}
      </div>
      <div className="conv-scan-actions">
        <button className="button button-primary" type="button" disabled={!total} onClick={togglePlay}>
          {playing ? 'Pause' : total > 0 && written === total ? 'Replay' : 'Play'}
        </button>
        <button className="button button-outline" type="button" disabled={!total || playing || written === total} onClick={step}>Step</button>
        <button className="button button-outline" type="button" disabled={!total} onClick={rewind}>Restart</button>
      </div>
    </div>
    <section className="lesson-configuration conv-editors" id="tensor-editors" aria-label="Editable tensors" hidden={!editing}>
      {editing && <>
        <div className="lesson-section-heading">
          <h3>Editable tensors</h3>
          <button className="graph-action" type="button" onClick={() => { rewind(); setEditable(defaults()); }}>Reset values</button>
        </div>
        <div className="lesson-input-editors">
          {lesson.inputs.map((tensor, tensorIndex) => <TensorEditor
            key={tensor.label}
            label={tensor.label}
            columns={tensor.values.length / tensor.rows}
            shape={tensor.shape}
            values={editable[tensorIndex]}
            onChange={(cellIndex, value) => {
              rewind();
              setEditable((current) => current.map((tensor, i) => i === tensorIndex
                ? tensor.map((cell, j) => j === cellIndex ? value : cell)
                : tensor));
            }}
          />)}
        </div>
      </>}
    </section>
    {simulation && frame && value !== undefined ? <>
      <div className="simulation-board">
        <div className="simulation-inputs">
          {lesson.inputs.map((tensor, i) => <TensorGrid key={tensor.label}
            tensor={{ ...tensor, values: simulation.inputs[i] }}
            activeCells={frame.sources.filter((cell) => cell.tensor === i).map((cell) => cell.index)}
          />)}
        </div>
        <section className="simulation-calculation lesson-tensor" aria-label="Current calculation">
          <h3 className="lesson-tensor-label">Current calculation</h3>
          <output className="simulation-equation" aria-live={playing ? 'off' : 'polite'}>
            {frame.equation} = {formatLessonValue(value)}
          </output>
          {frame.work && <TensorGrid tensor={frame.work} />}
        </section>
        <div className="simulation-outputs">
          {simulation.outputs.map((tensor, i) => {
            const offset = outputOffsets[i];
            return <TensorGrid key={tensor.label} tensor={tensor}
              activeCells={[active - offset]}
              written={written - offset}
              onInspect={(index) => {
                setPlaying(false);
                setInspected(offset + index);
              }}
            />;
          })}
        </div>
      </div>
      <div className="conv-scan-progress">
        <progress max={total} value={written} aria-label="Output cells written" />
        <span aria-live={playing ? 'off' : 'polite'}>{written} of {total} output cells</span>
      </div>
      {lesson.graph && <ActivationPlot
        graph={lesson.graph}
        inputs={simulation.inputs[0]}
        outputs={simulation.outputs[0].values}
        active={active}
      />}
    </> : <p className="lesson-error" role="status">Enter a number from −1e100 to 1e100 in each input cell.</p>}
  </section>;
}
