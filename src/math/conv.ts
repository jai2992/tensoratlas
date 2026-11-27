import type { ConvSpec, TensorShape } from '../types';

export interface ConvResult {
  outputShape: TensorShape;
  outputChannels: number;
  outputSpatial: number[];
  values: Float32Array;
  syntheticInput: Float32Array;
  selectedOutputChannel: number;
}

export function calculateOutputShape(shape: number[], weightShape: number[], stride: number[], pads: number[], dilation: number[], groups: number): number[] {
  const dimensions = weightShape.length - 2;
  const spatial: number[] = [];
  for (let axis = 0; axis < dimensions; axis += 1) {
    const input = shape[axis + 2];
    const kernel = weightShape[axis + 2];
    const effectiveKernel = dilation[axis] * (kernel - 1) + 1;
    const before = pads[axis] || 0;
    const after = pads[axis + dimensions] || 0;
    spatial.push(Math.floor((input + before + after - effectiveKernel) / stride[axis]) + 1);
  }
  return [shape[0], weightShape[0], ...spatial];
}

function product(values: number[]): number { return values.reduce((total, value) => total * value, 1); }

function unravel(index: number, shape: number[]): number[] {
  const point = new Array(shape.length);
  for (let axis = shape.length - 1; axis >= 0; axis -= 1) {
    point[axis] = index % shape[axis];
    index = Math.floor(index / shape[axis]);
  }
  return point;
}

export function createSyntheticInput(shape: number[]): Float32Array {
  const values = new Float32Array(product(shape));
  // A deterministic, bounded signal keeps previews repeatable while exposing signed products.
  for (let i = 0; i < values.length; i += 1) values[i] = Math.sin((i + 1) * 0.173) * 0.8 + Math.cos((i + 3) * 0.071) * 0.2;
  return values;
}

export function runConvolution(spec: ConvSpec): ConvResult {
  const { inputShape, weightShape, stride, pads, dilation, groups } = spec;
  const dims = spec.dimensions;
  const outputShape = calculateOutputShape(inputShape, weightShape, stride, pads, dilation, groups);
  const batch = outputShape[0];
  const outputChannels = weightShape[0];
  const inputChannels = inputShape[1];
  const channelsPerGroup = inputChannels / groups;
  const outputsPerGroup = outputChannels / groups;
  const kernelShape = weightShape.slice(2);
  const outputSpatial = outputShape.slice(2);
  const inputSpatial = inputShape.slice(2);
  const outputPositions = product(outputSpatial);
  const input = createSyntheticInput(inputShape);
  const selectedOutputChannel = spec.selectedOutputChannel === undefined ? 0 : spec.selectedOutputChannel;
  const output = new Float32Array(batch * outputPositions);
  const kernelPositions = product(kernelShape);

  for (let n = 0; n < batch; n += 1) {
    for (let oc = selectedOutputChannel; oc <= selectedOutputChannel; oc += 1) {
      const group = Math.floor(oc / outputsPerGroup);
      for (let outIndex = 0; outIndex < outputPositions; outIndex += 1) {
        const outPoint = unravel(outIndex, outputSpatial);
        let sum = Math.fround(spec.bias?.[oc] || 0);
        for (let localIc = 0; localIc < channelsPerGroup; localIc += 1) {
          const ic = group * channelsPerGroup + localIc;
          for (let kernelIndex = 0; kernelIndex < kernelPositions; kernelIndex += 1) {
            const kernelPoint = unravel(kernelIndex, kernelShape);
            const inputPoint = kernelPoint.map((offset, axis) => outPoint[axis] * stride[axis] - (pads[axis] || 0) + offset * dilation[axis]);
            if (inputPoint.some((point, axis) => point < 0 || point >= inputSpatial[axis])) continue;
            const inputOffset = ((n * inputChannels + ic) * product(inputSpatial)) + inputPoint.reduce((acc, point, axis) => acc * inputSpatial[axis] + point, 0);
            const weightOffset = ((oc * channelsPerGroup + localIc) * kernelPositions) + kernelIndex;
            sum = Math.fround(sum + input[inputOffset] * spec.weights[weightOffset]);
          }
        }
        output[n * outputPositions + outIndex] = sum;
      }
    }
  }
  return { outputShape, outputChannels, outputSpatial, values: output, syntheticInput: input, selectedOutputChannel };
}

export function outputAt(spec: ConvSpec, result: ConvResult, batch: number, outputChannel: number, position: number[]): number {
  if (outputChannel === result.selectedOutputChannel) {
    const index = position.reduce((acc, point, axis) => acc * result.outputSpatial[axis] + point, 0);
    return result.values[batch * result.outputSpatial.reduce((a, b) => a * b, 1) + index];
  }
  const outPoint = position;
  const channelsPerGroup = spec.inputShape[1] / spec.groups;
  const outputsPerGroup = result.outputChannels / spec.groups;
  const group = Math.floor(outputChannel / outputsPerGroup);
  const kernelShape = spec.weightShape.slice(2);
  let sum = Math.fround(spec.bias?.[outputChannel] || 0);
  for (let localIc = 0; localIc < channelsPerGroup; localIc += 1) {
    const ic = group * channelsPerGroup + localIc;
    for (let kernelIndex = 0; kernelIndex < product(kernelShape); kernelIndex += 1) {
      const kernelPoint = unravel(kernelIndex, kernelShape);
      const inputPoint = kernelPoint.map((offset, axis) => outPoint[axis] * spec.stride[axis] - (spec.pads[axis] || 0) + offset * spec.dilation[axis]);
      if (inputPoint.some((point, axis) => point < 0 || point >= spec.inputShape[axis + 2])) continue;
      const inputOffset = ((batch * spec.inputShape[1] + ic) * product(spec.inputShape.slice(2))) + inputPoint.reduce((acc, point, axis) => acc * spec.inputShape[axis + 2] + point, 0);
      const weightOffset = ((outputChannel * channelsPerGroup + localIc) * product(kernelShape)) + kernelIndex;
      sum = Math.fround(sum + result.syntheticInput[inputOffset] * spec.weights[weightOffset]);
    }
  }
  return sum;
}

export function macTerms(spec: Omit<ConvSpec, 'weights'> & { weights: ArrayLike<number> }, activations: ArrayLike<number>, outputChannel: number, position: number[]): { channel: number; inputPosition: number[]; kernelPosition: number[]; input: number; weight: number; product: number; valid: boolean }[] {
  const inputSpatial = spec.inputShape.slice(2);
  const kernelShape = spec.weightShape.slice(2);
  const channelsPerGroup = spec.inputShape[1] / spec.groups;
  const outputsPerGroup = spec.weightShape[0] / spec.groups;
  const group = Math.floor(outputChannel / outputsPerGroup);
  const terms = [];
  const totalKernel = product(kernelShape);
  for (let localIc = 0; localIc < channelsPerGroup; localIc += 1) {
    const channel = group * channelsPerGroup + localIc;
    for (let k = 0; k < totalKernel; k += 1) {
      const kernelPosition = unravel(k, kernelShape);
      const inputPosition = kernelPosition.map((offset, axis) => position[axis] * spec.stride[axis] - (spec.pads[axis] || 0) + offset * spec.dilation[axis]);
      const valid = !inputPosition.some((point, axis) => point < 0 || point >= inputSpatial[axis]);
      const inputOffset = (channel * product(inputSpatial)) + inputPosition.reduce((acc, point, axis) => acc * inputSpatial[axis] + Math.max(0, Math.min(inputSpatial[axis] - 1, point)), 0);
      const weightOffset = ((outputChannel * channelsPerGroup + localIc) * totalKernel) + k;
      const value = valid ? activations[inputOffset] : 0;
      const weight = spec.weights[weightOffset];
      terms.push({ channel, inputPosition, kernelPosition, input: value, weight, product: value * weight, valid });
    }
  }
  return terms;
}

export function formatShape(shape?: number[]): string { return shape ? `[${shape.map((dimension) => dimension < 0 ? '?' : dimension).join(' × ')}]` : '[shape unknown]'; }
