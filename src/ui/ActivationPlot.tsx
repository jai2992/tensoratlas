import React, { useLayoutEffect, useRef } from 'react';
import { formatLessonValue } from './layerLessons';
import type { ActivationGraph } from './layerLessons';

const inputLimit = 6;

type PlotProps = {
  graph: ActivationGraph;
  inputs: number[];
  outputs: number[];
  active: number;
};

export default function ActivationPlot({ graph, inputs, outputs, active }: PlotProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const curve = graph.kind === 'curve';
  const axisLabel = curve ? 'Output y' : graph.logarithmic ? 'Log-probability' : 'Probability';
  const outsideCurve = curve && Math.abs(inputs[active]) > inputLimit;

  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    const draw = () => {
      const { width, height } = canvas.getBoundingClientRect();
      if (width === 0 || height === 0) return;
      const palette = window.getComputedStyle(canvas);
      const color = (name: string) => palette.getPropertyValue(name).trim();
      const axis = color('--axis-line');
      const grid = color('--grid-line');
      const text = color('--muted-readable');
      const accent = color('--accent');
      const activeColor = color('--accent-bright');
      const activeStroke = color('--panel2');
      const density = window.devicePixelRatio || 1;
      canvas.width = Math.round(width * density);
      canvas.height = Math.round(height * density);
      ctx.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);

      const left = 69;
      const right = width - 19;
      const top = 24;
      const bottom = height - 44;
      if (right <= left || bottom <= top) return;
      const plotWidth = right - left;
      const minimumLog = graph.kind === 'scores' && graph.logarithmic ? Math.min(-1, ...outputs) : 0;
      const yTicks = graph.kind === 'curve' ? graph.ticks : graph.logarithmic
        ? [minimumLog, minimumLog / 2, 0] : [0, 0.25, 0.5, 0.75, 1];
      const minTick = yTicks[0];
      const maxTick = yTicks[yTicks.length - 1];
      const padding = graph.kind === 'curve' ? (maxTick - minTick) * 0.08 : 0;
      const y = (value: number) => bottom - (value - minTick + padding) / (maxTick - minTick + 2 * padding) * (bottom - top);

      ctx.font = '11px ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (const tick of yTicks) {
        line(ctx, left, y(tick), right, y(tick), tick === 0 ? axis : grid);
        ctx.fillStyle = text;
        const label = Math.abs(tick) >= 1e4 ? tick.toExponential(1) : formatLessonValue(tick);
        ctx.fillText(label, left - 8, y(tick));
      }
      ctx.textAlign = 'left';
      ctx.fillText(axisLabel, left, 10);
      ctx.textAlign = 'center';
      ctx.fillText(curve ? 'Input x' : 'Score index', left + plotWidth / 2, height - 9);

      if (graph.kind === 'curve') {
        const x = (value: number) => left + (value + inputLimit) / (inputLimit * 2) * plotWidth;
        const step = width < 500 ? 3 : 2;
        for (let tick = -inputLimit; tick <= inputLimit; tick += step) {
          line(ctx, x(tick), top, x(tick), bottom, tick === 0 ? axis : grid);
          ctx.fillStyle = text;
          ctx.fillText(formatLessonValue(tick), x(tick), bottom + 13);
        }

        ctx.beginPath();
        ctx.strokeStyle = accent;
        ctx.lineWidth = 2.5;
        for (let i = 0; i <= 240; i++) {
          const input = -inputLimit + i / 240 * inputLimit * 2;
          if (i === 0) ctx.moveTo(x(input), y(graph.evaluate(input)));
          else ctx.lineTo(x(input), y(graph.evaluate(input)));
        }
        ctx.stroke();

        const drawSample = (index: number, current: boolean) => {
          if (Math.abs(inputs[index]) > inputLimit) return;
          const centerX = x(inputs[index]);
          const centerY = y(outputs[index]);
          ctx.beginPath();
          ctx.arc(centerX, centerY, current ? 5.5 : 3.5, 0, Math.PI * 2);
          ctx.fillStyle = current ? activeColor : accent;
          ctx.fill();
          ctx.strokeStyle = activeStroke;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        };
        inputs.forEach((_, index) => { if (index !== active) drawSample(index, false); });
        drawSample(active, true);
      } else {
        const slotWidth = plotWidth / outputs.length;
        const barWidth = Math.min(94, slotWidth * 0.58);
        outputs.forEach((value, index) => {
          const center = left + (index + 0.5) * slotWidth;
          const valueY = y(value);
          const zeroY = y(0);
          ctx.fillStyle = index === active ? activeColor : accent;
          ctx.fillRect(center - barWidth / 2, Math.min(valueY, zeroY), barWidth, Math.abs(valueY - zeroY));
          ctx.fillStyle = index === active ? activeColor : text;
          ctx.fillText(String(index), center, bottom + 13);
        });
      }
    };
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [graph, inputs, outputs, active, axisLabel, curve]);

  return <figure className="activation-plot lesson-tensor">
    <figcaption className="activation-plot-heading">
      <h3>{curve ? 'Activation curve' : axisLabel + ' by score'}</h3>
      <output aria-live="off" className="activation-plot-value">
        {curve ? 'x' : `Score[${active}]`} = {formatLessonValue(inputs[active])} → {formatLessonValue(outputs[active])}
        {outsideCurve && ' · Outside plotted range'}
      </output>
    </figcaption>
    <canvas ref={canvasRef} role="img" aria-label={curve
      ? 'Input versus output, from input minus six to six. The active sample is highlighted.'
      : `${axisLabel} for each input score. The active score is highlighted.`} />
  </figure>;
}

function line(ctx: CanvasRenderingContext2D, x1: number, y1: number, x2: number, y2: number, color: string) {
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.stroke();
}
