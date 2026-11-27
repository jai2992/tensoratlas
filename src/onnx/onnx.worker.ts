/// <reference lib="webworker" />
import type { ModelGraph, ModelNode, TensorMeta, TensorShape } from '../types';

type Field = number | string | Uint8Array;
const utf8 = new TextDecoder();

function readVarint(bytes: Uint8Array, cursor: { value: number }): number {
  let result = 0;
  let multiplier = 1;
  for (let count = 0; count < 10; count += 1) {
    const byte = bytes[cursor.value++];
    if (byte === undefined) throw new Error('The ONNX file ended unexpectedly.');
    result += (byte & 0x7f) * multiplier;
    if (byte < 0x80) return result;
    multiplier *= 128;
  }
  throw new Error('Invalid ONNX protobuf varint.');
}

function fields(bytes: Uint8Array): Map<number, Field[]> {
  const result = new Map<number, Field[]>();
  const cursor = { value: 0 };
  while (cursor.value < bytes.length) {
    const tag = readVarint(bytes, cursor);
    const field = Math.floor(tag / 8);
    const wire = tag & 7;
    let value: Field;
    if (wire === 0) value = readVarint(bytes, cursor);
    else if (wire === 1) {
      if (cursor.value + 8 > bytes.length) throw new Error('Invalid fixed64 field in ONNX file.');
      value = bytes.subarray(cursor.value, cursor.value + 8); cursor.value += 8;
    } else if (wire === 2) {
      const length = readVarint(bytes, cursor);
      if (length < 0 || cursor.value + length > bytes.length) throw new Error('Invalid length-delimited field in ONNX file.');
      value = bytes.subarray(cursor.value, cursor.value + length); cursor.value += length;
    } else if (wire === 5) {
      if (cursor.value + 4 > bytes.length) throw new Error('Invalid fixed32 field in ONNX file.');
      value = bytes.subarray(cursor.value, cursor.value + 4); cursor.value += 4;
    } else throw new Error('Unsupported ONNX protobuf wire type.');
    const list = result.get(field) || [];
    list.push(value); result.set(field, list);
  }
  return result;
}

function list(map: Map<number, Field[]>, field: number): Field[] { return map.get(field) || []; }
function first(map: Map<number, Field[]>, field: number): Field | undefined { return list(map, field)[0]; }
function child(value: Field | undefined): Map<number, Field[]> { return value instanceof Uint8Array ? fields(value) : new Map(); }
function str(value: Field | undefined): string { return value instanceof Uint8Array ? utf8.decode(value) : ''; }
function ints(value: Field | undefined): number[] {
  if (typeof value === 'number') return [value];
  if (!(value instanceof Uint8Array)) return [];
  const cursor = { value: 0 };
  const result: number[] = [];
  while (cursor.value < value.length) result.push(readVarint(value, cursor));
  return result;
}
function float32(value: Field | undefined): number | undefined {
  if (!(value instanceof Uint8Array) || value.length < 4) return undefined;
  return new DataView(value.buffer, value.byteOffset, 4).getFloat32(0, true);
}

function shapeOf(valueInfo: Uint8Array): { name: string; shape?: number[]; dataType?: number } {
  const info = fields(valueInfo);
  const name = str(first(info, 1));
  const type = child(first(info, 2));
  const tensor = child(first(type, 1));
  const shapeProto = child(first(tensor, 2));
  const shape = list(shapeProto, 1).map((dim) => {
    const d = child(dim);
    const concrete = first(d, 1);
    if (typeof concrete === 'number') return concrete;
    return -1;
  });
  return { name, shape: shape.length ? shape : undefined, dataType: first(tensor, 1) as number | undefined };
}

function tensorMeta(value: Uint8Array): { meta: TensorMeta; dataType: number; raw?: Uint8Array; floatData: number[]; intData: number[] } {
  const tensor = fields(value);
  const dims = list(tensor, 1).flatMap((entry) => ints(entry));
  const dataType = Number(first(tensor, 2) || 1);
  const name = str(first(tensor, 8));
  const packedFloats = list(tensor, 4);
  const floatData: number[] = [];
  for (const entry of packedFloats) {
    if (entry instanceof Uint8Array) {
      for (let i = 0; i + 3 < entry.length; i += 4) floatData.push(new DataView(entry.buffer, entry.byteOffset + i, 4).getFloat32(0, true));
    }
  }
  const intData: number[] = list(tensor, 5).flatMap((entry) => ints(entry));
  return { meta: { name, shape: dims, dataType }, dataType, raw: first(tensor, 9) as Uint8Array | undefined, floatData, intData };
}

function tensorPreview(tensor: ReturnType<typeof tensorMeta>, offset: number, limit: number): { values: string[]; total: number; offset: number } {
  const total = tensor.meta.shape?.reduce((a, b) => a * b, 1) || 0;
  const start = Math.max(0, Math.min(total, Math.floor(offset)));
  const end = Math.min(total, start + Math.max(1, Math.min(128, Math.floor(limit))));
  const values: string[] = [];
  if (tensor.raw) {
    const width: Record<number, number> = { 1: 4, 10: 2, 11: 8, 2: 1, 3: 1, 4: 2, 5: 2, 6: 4, 7: 8, 9: 1, 12: 4, 13: 8 };
    const bytes = width[tensor.dataType];
    if (!bytes || tensor.raw.byteLength < end * bytes) throw new Error(`Tensor preview is unavailable for data type ${tensor.dataType}.`);
    const view = new DataView(tensor.raw.buffer, tensor.raw.byteOffset, tensor.raw.byteLength);
    for (let i = start; i < end; i += 1) {
      let value: number | bigint;
      if (tensor.dataType === 1) value = view.getFloat32(i * 4, true);
      else if (tensor.dataType === 10) value = halfToFloat(view.getUint16(i * 2, true));
      else if (tensor.dataType === 11) value = view.getFloat64(i * 8, true);
      else if (tensor.dataType === 2 || tensor.dataType === 9) value = view.getUint8(i);
      else if (tensor.dataType === 3) value = view.getInt8(i);
      else if (tensor.dataType === 4) value = view.getUint16(i * 2, true);
      else if (tensor.dataType === 5) value = view.getInt16(i * 2, true);
      else if (tensor.dataType === 6) value = view.getInt32(i * 4, true);
      else if (tensor.dataType === 7) value = view.getBigInt64(i * 8, true);
      else if (tensor.dataType === 12) value = view.getUint32(i * 4, true);
      else if (tensor.dataType === 13) value = view.getBigUint64(i * 8, true);
      else throw new Error(`Tensor preview is unavailable for data type ${tensor.dataType}.`);
      values.push(String(value));
    }
  } else if (tensor.floatData.length) values.push(...tensor.floatData.slice(start, end).map(String));
  else if (tensor.intData.length) values.push(...tensor.intData.slice(start, end).map(String));
  else throw new Error('This initializer does not contain inline tensor data.');
  return { values, total, offset: start };
}

function attribute(value: Uint8Array): [string, number | number[] | string] | undefined {
  const a = fields(value);
  const name = str(first(a, 1));
  if (!name) return undefined;
  if (first(a, 8) !== undefined) return [name, list(a, 8).flatMap(ints)];
  if (first(a, 7) instanceof Uint8Array) {
    const raw = first(a, 7) as Uint8Array;
    const values: number[] = [];
    for (let i = 0; i + 3 < raw.length; i += 4) values.push(new DataView(raw.buffer, raw.byteOffset + i, 4).getFloat32(0, true));
    return [name, values];
  }
  if (first(a, 3) !== undefined) return [name, Number(first(a, 3))];
  if (first(a, 2) !== undefined) return [name, float32(first(a, 2)) || 0];
  if (first(a, 4) instanceof Uint8Array) return [name, str(first(a, 4))];
  return undefined;
}

function convShape(input: number[], weights: number[], attrs: Record<string, number | number[] | string>): number[] | undefined {
  if (input.length < 3 || weights.length !== input.length) return undefined;
  const dimensions = input.length - 2;
  const stride = attrs.strides as number[] || new Array(dimensions).fill(1);
  const dilation = attrs.dilations as number[] || new Array(dimensions).fill(1);
  const pads = attrs.pads as number[] || new Array(dimensions * 2).fill(0);
  const autoPad = attrs.auto_pad as string;
  const spatial = [];
  for (let i = 0; i < dimensions; i += 1) {
    if (input[i + 2] < 0) { spatial.push(-1); continue; }
    const effective = dilation[i] * (weights[i + 2] - 1) + 1;
    let before = pads[i] || 0;
    let after = pads[i + dimensions] || 0;
    if (autoPad === 'VALID') before = after = 0;
    let out: number;
    if (autoPad === 'SAME_UPPER' || autoPad === 'SAME_LOWER') out = Math.ceil(input[i + 2] / stride[i]);
    else out = Math.floor((input[i + 2] + before + after - effective) / stride[i]) + 1;
    spatial.push(out);
  }
  return [input[0], weights[0], ...spatial];
}

function broadcastShape(shapes: (number[] | undefined)[]): number[] | undefined {
  const known = shapes.filter((shape): shape is number[] => !!shape);
  if (!known.length) return undefined;
  const rank = Math.max(...known.map((shape) => shape.length));
  const result = new Array(rank).fill(1);
  for (const shape of known) for (let i = 0; i < shape.length; i += 1) {
    const at = rank - shape.length + i;
    const next = shape[i];
    if (result[at] === 1) result[at] = next;
    else if (next !== 1 && (next < 0 || result[at] < 0)) result[at] = -1;
    else if (next !== 1 && result[at] !== next) result[at] = Math.max(result[at], next);
  }
  return result;
}

function parseModel(buffer: ArrayBuffer): { graph: ModelGraph; tensorData: Map<string, ReturnType<typeof tensorMeta>> } {
  const model = fields(new Uint8Array(buffer));
  const graphProto = first(model, 7);
  if (!(graphProto instanceof Uint8Array)) throw new Error('This file does not contain an ONNX graph.');
  const graph = fields(graphProto);
  const opsets = list(model, 8).filter((item): item is Uint8Array => item instanceof Uint8Array).map((item) => {
    const opset = fields(item);
    return { domain: str(first(opset, 1)) || 'ai.onnx', version: Number(first(opset, 2) || 0) };
  });
  const tensors = list(graph, 5).filter((item): item is Uint8Array => item instanceof Uint8Array).map(tensorMeta);
  const tensorData = new Map(tensors.map((tensor) => [tensor.meta.name, tensor]));
  const shapeMap = new Map<string, number[]>();
  tensors.forEach((tensor) => { if (tensor.meta.shape) shapeMap.set(tensor.meta.name, tensor.meta.shape); });
  const info = [...list(graph, 11), ...list(graph, 12), ...list(graph, 13)].filter((item): item is Uint8Array => item instanceof Uint8Array).map(shapeOf);
  info.forEach((entry) => { if (entry.shape) shapeMap.set(entry.name, entry.shape); });
  const nodes: ModelNode[] = list(graph, 1).filter((item): item is Uint8Array => item instanceof Uint8Array).map((rawNode, id) => {
    const node = fields(rawNode);
    const inputs = list(node, 1).map(str);
    const outputs = list(node, 2).map(str);
    const name = str(first(node, 3)) || `${str(first(node, 4))}_${id}`;
    const opType = str(first(node, 4));
    const attributes = Object.fromEntries(list(node, 5).filter((a): a is Uint8Array => a instanceof Uint8Array).map(attribute).filter((v): v is [string, number | number[] | string] => !!v));
    const weight = tensorData.get(inputs[1]);
    const bias = tensorData.get(inputs[2]);
    const inputShapes = inputs.map((input) => shapeMap.get(input));
    let outputShape: number[] | undefined;
    if (opType === 'Conv' && inputShapes[0] && weight?.meta.shape) outputShape = convShape(inputShapes[0], weight.meta.shape, attributes);
    else if (opType === 'Transpose' && inputShapes[0]) {
      const perm = attributes.perm as number[] || inputShapes[0].map((_, i) => inputShapes[0]!.length - 1 - i);
      outputShape = perm.map((axis) => inputShapes[0]![axis]);
    } else if (['Relu', 'Identity', 'LogSoftmax', 'Softmax'].includes(opType)) outputShape = inputShapes[0];
    else if (opType === 'Add') outputShape = broadcastShape(inputShapes);
    else if (opType === 'Flatten' && inputShapes[0]) outputShape = [inputShapes[0][0], inputShapes[0].slice(1).reduce((a, b) => a * b, 1)];
    else if (opType === 'Reshape' && inputs[1] && tensorData.has(inputs[1])) outputShape = tensorData.get(inputs[1])!.intData;
    const outputShapes = outputs.map((output) => shapeMap.get(output) || outputShape);
    outputs.forEach((output) => { if (outputShape) shapeMap.set(output, outputShape!); });
    return { id, name, opType, inputs, outputs, attributes, inputShapes, outputShapes, weightShape: weight?.meta.shape, weightName: weight ? inputs[1] : undefined, biasName: bias ? inputs[2] : undefined };
  });
  const inputs = list(graph, 11).filter((v): v is Uint8Array => v instanceof Uint8Array).map((v) => { const s = shapeOf(v); return { name: s.name, shape: s.shape, dataType: s.dataType }; }).filter((entry) => !tensorData.has(entry.name));
  const outputs = list(graph, 12).filter((v): v is Uint8Array => v instanceof Uint8Array).map((v) => { const s = shapeOf(v); return { name: s.name, shape: s.shape, dataType: s.dataType }; });
  const name = str(first(graph, 2)) || 'Imported model';
  return { graph: { name, metadata: {
    producer: str(first(model, 2)) || undefined,
    producerVersion: str(first(model, 3)) || undefined,
    domain: str(first(model, 4)) || undefined,
    modelVersion: typeof first(model, 5) === 'number' ? first(model, 5) as number : undefined,
    irVersion: typeof first(model, 1) === 'number' ? first(model, 1) as number : undefined,
    opsets,
  }, nodes, inputs, outputs, initializers: tensors.map((t) => t.meta), byteLength: buffer.byteLength }, tensorData };
}

function halfToFloat(value: number): number {
  const sign = (value & 0x8000) ? -1 : 1;
  const exponent = (value >> 10) & 0x1f;
  const fraction = value & 0x3ff;
  if (exponent === 0) return sign * Math.pow(2, -14) * (fraction / 1024);
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

function decodeTensor(tensor: ReturnType<typeof tensorMeta>): Float32Array {
  const count = tensor.meta.shape?.reduce((a, b) => a * b, 1) || 0;
  const result = new Float32Array(count);
  const raw = tensor.raw;
  if (raw) {
    const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    const width: Record<number, number> = { 1: 4, 10: 2, 11: 8, 2: 1, 3: 1, 4: 2, 5: 2, 6: 4, 7: 8, 9: 1, 12: 4, 13: 8 };
    const bytes = width[tensor.dataType];
    if (!bytes || raw.byteLength < count * bytes) throw new Error(`Unsupported or truncated tensor data (${tensor.dataType}).`);
    for (let i = 0; i < count; i += 1) {
      if (tensor.dataType === 1) result[i] = view.getFloat32(i * 4, true);
      else if (tensor.dataType === 10) result[i] = halfToFloat(view.getUint16(i * 2, true));
      else if (tensor.dataType === 11) result[i] = view.getFloat64(i * 8, true);
      else if (tensor.dataType === 2) result[i] = view.getUint8(i);
      else if (tensor.dataType === 3) result[i] = view.getInt8(i);
      else if (tensor.dataType === 9) result[i] = view.getUint8(i);
      else if (tensor.dataType === 4) result[i] = view.getUint16(i * 2, true);
      else if (tensor.dataType === 5) result[i] = view.getInt16(i * 2, true);
      else if (tensor.dataType === 6) result[i] = view.getInt32(i * 4, true);
      else if (tensor.dataType === 7) result[i] = Number(view.getBigInt64(i * 8, true));
      else if (tensor.dataType === 12) result[i] = view.getUint32(i * 4, true);
      else if (tensor.dataType === 13) result[i] = Number(view.getBigUint64(i * 8, true));
    }
  } else if (tensor.floatData.length) result.set(tensor.floatData.slice(0, count));
  else if (tensor.intData.length) result.set(tensor.intData.slice(0, count));
  else throw new Error('The selected Conv weights have no embedded tensor data.');
  return result;
}

let parsed: ReturnType<typeof parseModel> | undefined;
self.onmessage = async (event: MessageEvent) => {
  const data = event.data as { type: string; buffer?: ArrayBuffer; nodeId?: number; tensorName?: string; offset?: number; limit?: number };
  try {
    if (data.type === 'parse' && data.buffer) {
      parsed = parseModel(data.buffer);
      self.postMessage({ type: 'parsed', graph: parsed.graph });
    } else if (data.type === 'weights' && parsed && data.nodeId !== undefined) {
      const node = parsed.graph.nodes[data.nodeId];
      if (!node?.weightName) throw new Error('This Conv node has no embedded weights.');
      const weights = decodeTensor(parsed.tensorData.get(node.weightName)!);
      const bias = node.biasName ? decodeTensor(parsed.tensorData.get(node.biasName)!) : undefined;
      const transfer: Transferable[] = [weights.buffer];
      if (bias) transfer.push(bias.buffer);
      self.postMessage({ type: 'weights', nodeId: data.nodeId, weights, bias }, transfer);
    } else if (data.type === 'tensor-preview' && parsed && data.tensorName) {
      const tensor = parsed.tensorData.get(data.tensorName);
      if (!tensor) throw new Error('This tensor is not stored as an inline initializer.');
      const preview = tensorPreview(tensor, data.offset || 0, data.limit || 32);
      self.postMessage({ type: 'tensor-preview', tensorName: data.tensorName, ...preview });
    }
  } catch (error) {
    self.postMessage({ type: data.type === 'parse' ? 'error' : data.type === 'tensor-preview' ? 'tensor-preview-error' : 'weights-error', tensorName: data.tensorName, message: error instanceof Error ? error.message : 'Unable to read this ONNX model.' });
  }
};

export {};
