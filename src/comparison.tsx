import React, { useState } from 'react';
import ReactDOM from 'react-dom';
import { calculateConvLesson, initialConvSettings, makeFilters, makeInputChannels } from './ui/convLesson';
import { TensorGrid } from './ui/LayerLessonVisual';
import './ui/styles.css';

const base = { ...initialConvSettings, inputWidth: 5, inputHeight: 5, inputChannels: 4, outputChannels: 4 };
const inputs = makeInputChannels(base, {}, 'numbers');
const modes = [
  { name: 'Standard', size: 3, groups: 1 },
  { name: 'Depthwise', size: 3, groups: 4 },
  { name: 'Pointwise', size: 1, groups: 1 },
  { name: 'Grouped', size: 3, groups: 2 },
];

function Comparison() {
  const [channel, setChannel] = useState(0);
  const [cell, setCell] = useState(12);
  return <>
    <label className="lesson-select">Output channel
      <select value={channel} onChange={event => setChannel(Number(event.target.value))}>
        {[0, 1, 2, 3].map(i => <option key={i} value={i}>Channel {i + 1}</option>)}
      </select>
    </label>
    <p>Each kernel has unit weights. The 3×3 kernels use one cell of zero padding so all four output grids line up. Select a cell in any grid to inspect that position across all four.</p>
    <div className="comparison-grid">{modes.map(({ name, size, groups }) => {
      const padding = Math.floor(size / 2);
      const settings = { ...base, kernelWidth: size, kernelHeight: size, groups,
        padTop: padding, padBottom: padding, padLeft: padding, padRight: padding };
      const filters = makeFilters(settings, {}, 'difference');
      for (const filter of filters) for (const plane of filter) for (const weight of plane) weight.text = '1';
      const result = calculateConvLesson(settings, inputs, filters, channel);
      if (!result.output) return <p key={name}>{result.error}</p>;
      const view = result.inspect(Math.floor(cell / 5), cell % 5);
      return <section className="comparison-card" key={name}>
        <h2>{name}</h2>
        <p>{size}×{size} · {groups} {groups === 1 ? 'group' : 'groups'} · {filters.flat(2).length} weights</p>
        <TensorGrid tensor={result.output} activeCells={[cell]} onInspect={setCell} />
        <h3>Input contributions</h3>
        {view.perChannel.map(({ channel: source, patch }, index) => <details key={source}>
          <summary>Input {source} · sum {view.totals[index]}</summary>
          <TensorGrid tensor={patch} />
        </details>)}
        <p>Output ({Math.floor(cell / 5) + 1}, {cell % 5 + 1}) = <strong>{view.value}</strong></p>
      </section>;
    })}</div>
  </>;
}

ReactDOM.render(<Comparison />, document.getElementById('comparison'));
