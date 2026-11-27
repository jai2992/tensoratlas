import { calculateOutputShape, macTerms } from '../math/conv';
import { lessonTensor, parseLessonValue } from './layerLessons';
import type { LessonTensor } from './layerLessons';

export type ConvLessonSettings = {
  inputHeight: number;
  inputWidth: number;
  inputChannels: number;
  outputChannels: number;
  kernelHeight: number;
  kernelWidth: number;
  groups: number;
  padTop: number;
  padRight: number;
  padBottom: number;
  padLeft: number;
  strideHeight: number;
  strideWidth: number;
};

export const initialConvSettings: ConvLessonSettings = {
  inputHeight: 12, inputWidth: 12, inputChannels: 1, outputChannels: 1,
  kernelHeight: 3, kernelWidth: 3, groups: 1,
  padTop: 0, padRight: 0, padBottom: 0, padLeft: 0, strideHeight: 1, strideWidth: 1,
};

export type ConvCell = { id: string; text: string };

export const inputPatterns = [
  { id: 'ring', label: 'Ring' },
  { id: 'edge', label: 'Vertical edge' },
  { id: 'square', label: 'Centered square' },
  { id: 'checker', label: 'Checkerboard' },
  { id: 'numbers', label: 'Counting grid' },
] as const;
export type InputPattern = typeof inputPatterns[number]['id'];

export const kernelPresets = [
  { id: 'top-edge', label: 'Top edge', weights: [-1, -1, -1, 1, 1, 1, 0, 0, 0] },
  { id: 'bottom-edge', label: 'Bottom edge', weights: [0, 0, 0, 1, 1, 1, -1, -1, -1] },
  { id: 'left-edge', label: 'Left edge', weights: [-1, 1, 0, -1, 1, 0, -1, 1, 0] },
  { id: 'right-edge', label: 'Right edge', weights: [0, 1, -1, 0, 1, -1, 0, 1, -1] },
  { id: 'sobel-x', label: 'Sobel · vertical edges', weights: [-1, 0, 1, -2, 0, 2, -1, 0, 1] },
  { id: 'sobel-y', label: 'Sobel · horizontal edges', weights: [-1, -2, -1, 0, 0, 0, 1, 2, 1] },
  { id: 'prewitt-x', label: 'Prewitt · vertical edges', weights: [-1, 0, 1, -1, 0, 1, -1, 0, 1] },
  { id: 'prewitt-y', label: 'Prewitt · horizontal edges', weights: [-1, -1, -1, 0, 0, 0, 1, 1, 1] },
  { id: 'laplacian', label: 'Laplacian · all edges', weights: [0, -1, 0, -1, 4, -1, 0, -1, 0] },
  { id: 'difference', label: 'Corner difference', weights: null },
] as const;
export type KernelPreset = typeof kernelPresets[number]['id'];

function inputValue(pattern: InputPattern, row: number, column: number, height: number, width: number, channel: number) {
  switch (pattern) {
    case 'ring': {
      const y = (row + 0.5 - height / 2) / (height * 0.36);
      const x = (column + 0.5 - width / 2) / (width * 0.30);
      const distanceFromRim = Math.abs(Math.hypot(x, y) - 1);
      return Math.round(Math.max(0, 1 - distanceFromRim * 3.3) * 10) / 10;
    }
    case 'edge': return column >= Math.floor(width / 2) ? 9 : 0;
    case 'square': return row >= Math.floor(height / 4) && row < Math.ceil(3 * height / 4) &&
      column >= Math.floor(width / 4) && column < Math.ceil(3 * width / 4) ? 9 : 0;
    case 'checker': return (row + column) % 2 === 0 ? 9 : 0;
    case 'numbers': return channel * height * width + row * width + column + 1;
  }
}

export type ConvInspection = {
  inputRow: number;
  inputColumn: number;
  perChannel: { channel: number; patch: LessonTensor; filter: LessonTensor; products: LessonTensor }[];
  totals: number[];
  value: number;
};

export function makeInputChannels(settings: ConvLessonSettings, edits: Record<string, string>, pattern: InputPattern) {
  const { inputHeight, inputWidth, inputChannels } = settings;
  const area = inputHeight * inputWidth;
  return Array.from({ length: inputChannels }, (_, channel) =>
    Array.from({ length: area }, (_, index) => {
      const row = Math.floor(index / inputWidth);
      const column = index % inputWidth;
      const id = `input-${channel}-${row}-${column}`;
      return { id, text: edits[id] ?? String(inputValue(pattern, row, column, inputHeight, inputWidth, channel)) };
    }),
  );
}

export function makeFilters(settings: ConvLessonSettings, edits: Record<string, string>, preset: KernelPreset) {
  const { inputChannels, outputChannels, groups, kernelHeight, kernelWidth } = settings;
  const inputPerGroup = inputChannels / groups;
  const outputPerGroup = outputChannels / groups;
  const area = kernelHeight * kernelWidth;
  const stencil = kernelHeight === 3 && kernelWidth === 3
    ? kernelPresets.find(({ id }) => id === preset)?.weights
    : null;
  return Array.from({ length: outputChannels }, (_, output) => {
    const group = Math.floor(output / outputPerGroup);
    return Array.from({ length: inputPerGroup }, (_, localChannel) => {
      const channel = group * inputPerGroup + localChannel;
      return Array.from({ length: area }, (_, index) => {
        const id = `filter-${output}-${channel}-${Math.floor(index / kernelWidth)}-${index % kernelWidth}`;
        const value = stencil?.[index] ?? (index === 0 ? 1 : index === area - 1 ? -1 : 0);
        return { id, text: edits[id] ?? String(value) };
      });
    });
  });
}

function sum(values: number[]) {
  return values.reduce((total, value) => total + value, 0);
}

export function calculateConvLesson(
  settings: ConvLessonSettings, inputs: ConvCell[][], filters: ConvCell[][][], outputChannel: number,
) {
  const { inputHeight, inputWidth, inputChannels, outputChannels, kernelHeight, kernelWidth, groups } = settings;
  const inputPerGroup = inputChannels / groups;
  const group = Math.floor(outputChannel / (outputChannels / groups));
  const firstInput = group * inputPerGroup;
  const inputShape = [1, inputChannels, inputHeight, inputWidth];
  const weightShape = [outputChannels, inputPerGroup, kernelHeight, kernelWidth];
  const stride = [settings.strideHeight, settings.strideWidth];
  const pads = [settings.padTop, settings.padLeft, settings.padBottom, settings.padRight];
  const dilation = [1, 1];
  const [, , height, width] = calculateOutputShape(inputShape, weightShape, stride, pads, dilation, groups);
  if (height < 1 || width < 1) return { error: 'The filter is larger than the padded input. Increase the input or padding, or shrink the filter.' } as const;

  const read = ({ text }: ConvCell) => parseLessonValue(text);
  const inputValues = inputs.map((plane) => plane.map(read));
  const weights = filters.map((filter) => filter.flat().map(read));
  if (!inputValues.slice(firstInput, firstInput + inputPerGroup).flat().every(Number.isFinite) || !weights[outputChannel].every(Number.isFinite)) {
    return { error: 'Enter a number from −1e100 to 1e100 in every input and filter cell used by this output channel.' } as const;
  }

  const spec = { dimensions: 2 as const, inputShape, weightShape, weights: weights.flat(), stride, pads, dilation, groups };
  const activations = inputValues.flat();
  const termsAt = (row: number, column: number) => macTerms(spec, activations, outputChannel, [row, column]);
  const kernelArea = kernelHeight * kernelWidth;
  const channelSums = (terms: ReturnType<typeof termsAt>) => Array.from({ length: inputPerGroup }, (_, localChannel) => {
    const start = localChannel * kernelArea;
    return sum(terms.slice(start, start + kernelArea).map((term) => term.product));
  });
  const outputValues = Array.from({ length: height * width }, (_, index) =>
    sum(channelSums(termsAt(Math.floor(index / width), index % width))),
  );

  return {
    output: lessonTensor(`Output channel ${outputChannel + 1}`, outputValues, height),
    shape: { height, width },
    inspect(row: number, column: number): ConvInspection {
      const terms = termsAt(row, column);
      const perChannel = Array.from({ length: inputPerGroup }, (_, localChannel) => {
        const start = localChannel * kernelArea;
        const channelTerms = terms.slice(start, start + kernelArea);
        const channel = channelTerms[0].channel + 1;
        const patch = lessonTensor(`Input patch · channel ${channel}`, channelTerms.map((term) => term.input), kernelHeight);
        patch.paddedCells = channelTerms.flatMap((term, index) => term.valid ? [] : [index]);
        return {
          channel,
          patch,
          filter: lessonTensor(`Filter · channel ${channel}`, channelTerms.map((term) => term.weight), kernelHeight),
          products: lessonTensor(`Products · channel ${channel}`, channelTerms.map((term) => term.product), kernelHeight),
        };
      });
      const totals = channelSums(terms);
      const value = outputValues[row * width + column];
      const [inputRow, inputColumn] = terms[0].inputPosition;
      return { inputRow, inputColumn, perChannel, totals, value };
    },
  } as const;
}
