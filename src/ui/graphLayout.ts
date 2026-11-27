import dagre from '@dagrejs/dagre';
import { Position } from '@xyflow/react';
import type { Edge, Node, XYPosition } from '@xyflow/react';
import type { ModelGraph, ModelNode, TensorMeta } from '../types';
import { formatShape } from '../math/conv';
import type { EdgeLabelPlacement } from './edgeLabelLayout';
import yoloLayout from './layouts/yolov8m-worldv2-conv-head.json';

type Port = {
  id: string;
  type: 'source' | 'target';
  side: Position;
  offset: number;
};

type GraphNodeData = {
  kind: 'operator' | 'input' | 'output';
  title: string;
  opType: string;
  modelNode?: ModelNode;
  parameters: { name: string; text: string }[];
  ports: Port[];
};

type GraphEdgeData = {
  tensors: TensorMeta[];
  points: XYPosition[];
  label: XYPosition;
  labelSide: 'start' | 'center';
  labelPlacement?: EdgeLabelPlacement;
};

export type FlowNode = Node<GraphNodeData, 'atlasNode'>;
export type FlowEdge = Edge<GraphEdgeData, 'tensor'>;
type SizedFlowNode = FlowNode & { width: number; height: number };

export type GraphLayout = {
  nodes: FlowNode[];
  edges: FlowEdge[];
  openingIds: { id: string }[];
};

type Wire = { source: string; target: string; tensors: Map<string, TensorMeta> };
type Point = [x: number, y: number];
type SavedLayout = {
  nodes: [id: string, title: string, opType: string, x: number, y: number, width: number, height: number][];
  wires: [source: string, target: string, tensors: string[], labelX: number, labelY: number, points: Point[]][];
};

// Geometry from the supplied Netron SVG. The ONNX graph remains the source of
// truth for operation names, tensor connections, and parameter previews.
const reference = yoloLayout as unknown as SavedLayout;
const REFERENCE_SCALE = 1.6;

export function shortTensorName(name: string) {
  const finalPart = name.split('/').filter(Boolean).pop() || name;
  return finalPart.length > 25 ? `${finalPart.slice(0, 12)}…${finalPart.slice(-9)}` : finalPart;
}

function makeNode(id: string, kind: GraphNodeData['kind'], title: string, opType: string, parameters: GraphNodeData['parameters'] = [], modelNode?: ModelNode): SizedFlowNode {
  const text = kind === 'operator' ? opType : title;
  const longestParameter = Math.max(0, ...parameters.map((parameter) => parameter.text.length));
  return {
    id,
    type: 'atlasNode',
    position: { x: 0, y: 0 },
    width: Math.min(208, Math.max(48, 7 * text.length + 16, 5.5 * longestParameter + 16)),
    height: 32 + (parameters.length ? 9 + 20 * parameters.length : 0),
    data: { kind, title, opType, parameters, modelNode, ports: [] },
  };
}

function edgeKey(source: string, target: string) {
  return `${source}--${target}`;
}

function getPort(node: SizedFlowNode, point: XYPosition, id: string, type: Port['type']): Port {
  const x = point.x - node.position.x;
  const y = point.y - node.position.y;
  const sides = [
    { side: Position.Top, distance: Math.abs(y), offset: x / node.width },
    { side: Position.Bottom, distance: Math.abs(node.height - y), offset: x / node.width },
    { side: Position.Left, distance: Math.abs(x), offset: y / node.height },
    { side: Position.Right, distance: Math.abs(node.width - x), offset: y / node.height },
  ];
  const { side, offset } = sides.reduce((closest, next) => next.distance < closest.distance ? next : closest);
  return { id, type, side, offset: Math.min(1, Math.max(0, offset)) * 100 };
}

function attachWire(wire: Wire, nodes: Map<string, SizedFlowNode>, points: XYPosition[], label: XYPosition, labelSide: GraphEdgeData['labelSide']): FlowEdge {
  const { source, target } = wire;
  const id = edgeKey(source, target);
  const from = nodes.get(source)!;
  const to = nodes.get(target)!;
  from.data.ports.push(getPort(from, points[0], id, 'source'));
  to.data.ports.push(getPort(to, points[points.length - 1], id, 'target'));
  return {
    id, type: 'tensor', source, target, sourceHandle: id, targetHandle: id,
    data: { tensors: [...wire.tensors.values()], points, label, labelSide },
  };
}

function matchesReference(nodes: Map<string, SizedFlowNode>, wires: Map<string, Wire>) {
  return (
    nodes.size === reference.nodes.length && wires.size === reference.wires.length &&
    reference.nodes.every(([id, title, opType]) => {
      const data = nodes.get(id)?.data;
      return data?.title === title && data.opType === opType;
    }) &&
    reference.wires.every(([source, target, names]) => {
      const wire = wires.get(edgeKey(source, target));
      return wire?.tensors.size === names.length && names.every((name) => wire.tensors.has(name));
    })
  );
}

function applyReference(nodes: Map<string, SizedFlowNode>, wires: Map<string, Wire>) {
  for (const [id, , , x, y, width, height] of reference.nodes) {
    const node = nodes.get(id)!;
    node.position = { x: x * REFERENCE_SCALE, y: y * REFERENCE_SCALE };
    node.width = width * REFERENCE_SCALE;
    node.height = height * REFERENCE_SCALE;
  }

  return reference.wires.map(([source, target, , labelX, labelY, points]) => attachWire(
    wires.get(edgeKey(source, target))!,
    nodes,
    points.map(([x, y]) => ({ x: x * REFERENCE_SCALE, y: y * REFERENCE_SCALE })),
    { x: labelX * REFERENCE_SCALE, y: labelY * REFERENCE_SCALE },
    'start',
  ));
}

type PreviewDirection = 'LR' | 'TB';

function arrangeGraph(nodes: Map<string, SizedFlowNode>, wires: Map<string, Wire>, previewDirection?: PreviewDirection) {
  if (!nodes.size) return [];
  const layout = new dagre.graphlib.Graph().setGraph({
    rankdir: previewDirection ?? 'TB',
    nodesep: 30,
    ranksep: previewDirection ? 20 : 34,
    ranker: nodes.size > 3000 ? 'longest-path' : 'network-simplex',
  });
  for (const node of nodes.values()) layout.setNode(node.id, { width: node.width, height: node.height });
  for (const wire of wires.values()) {
    if (previewDirection) {
      layout.setEdge(wire.source, wire.target, {});
      continue;
    }
    const tensors = [...wire.tensors.values()];
    const textWidth = Math.max(...tensors.map(({ name, shape }) => Math.max(shortTensorName(name).length, formatShape(shape).length)));
    layout.setEdge(wire.source, wire.target, {
      width: Math.min(180, textWidth * 5 + 16),
      height: 8 + tensors.length * 22,
      labeloffset: 10,
    });
  }
  dagre.layout(layout);

  for (const node of nodes.values()) {
    const { x, y } = layout.node(node.id);
    node.position = { x: x - node.width / 2, y: y - node.height / 2 };
  }
  return [...wires.values()].map((wire) => {
    const { points, x, y } = layout.edge(wire.source, wire.target);
    const label = Number.isFinite(x) && Number.isFinite(y) ? { x, y } : points[Math.floor(points.length / 2)];
    return attachWire(wire, nodes, points, label, 'center');
  });
}

function measurePreviewNode(node: SizedFlowNode): SizedFlowNode {
  const { width, height } = node;
  return {
    ...node,
    measured: { width, height },
    handles: node.data.ports.map(({ id, type, side, offset }) => ({
      id,
      type,
      position: side,
      width: 0,
      height: 0,
      x: side === Position.Left ? 0 : side === Position.Right ? width : width * offset / 100,
      y: side === Position.Top ? 0 : side === Position.Bottom ? height : height * offset / 100,
    })),
  };
}

export function layoutGraph(graph: ModelGraph, previewDirection?: PreviewDirection): GraphLayout {
  const nodes = new Map<string, SizedFlowNode>();
  const producers = new Map<string, { id: string; shape?: number[] }>();
  const initializers = new Map(graph.initializers.map((tensor) => [tensor.name, tensor]));
  const wires = new Map<string, Wire>();

  graph.inputs.forEach(({ name, shape }, index) => {
    const id = `model-input-${index}`;
    nodes.set(id, makeNode(id, 'input', name, 'Input'));
    if (!initializers.has(name)) producers.set(name, { id, shape });
  });

  for (const operator of graph.nodes) {
    const id = `operator-${operator.id}`;
    const parameters = operator.inputs.flatMap((name, index) => {
      const tensor = initializers.get(name);
      if (!tensor) return [];
      const label = name === operator.weightName ? 'Weights' : name === operator.biasName ? 'Bias' : `Parameter ${index + 1}`;
      return [{ name, text: tensor.shape?.length ? `${label} · ${tensor.shape.map((n) => n < 0 ? '?' : n).join('×')}` : label }];
    });
    const summary = parameters.length <= 2 ? parameters : [
      ...parameters.slice(0, 1),
      { name: parameters.slice(1).map((parameter) => parameter.name).join('\n'), text: `+${parameters.length - 1} parameters` },
    ];
    nodes.set(id, makeNode(id, 'operator', operator.name, operator.opType, previewDirection ? [] : summary, operator));
    operator.outputs.forEach((name, index) => {
      if (name) producers.set(name, { id, shape: operator.outputShapes[index] });
    });
  }

  function connect(name: string, target: string, shape?: number[]) {
    const from = producers.get(name);
    if (!from) return;
    const id = edgeKey(from.id, target);
    const wire = wires.get(id) ?? { source: from.id, target, tensors: new Map<string, TensorMeta>() };
    wire.tensors.set(name, { name, shape: shape ?? from.shape });
    wires.set(id, wire);
  }

  for (const operator of graph.nodes) {
    operator.inputs.forEach((name, index) => connect(name, `operator-${operator.id}`, operator.inputShapes[index]));
  }
  graph.outputs.forEach(({ name, shape }, index) => {
    const id = `model-output-${index}`;
    nodes.set(id, makeNode(id, 'output', name, 'Output'));
    connect(name, id, shape);
  });

  const edges = !previewDirection && matchesReference(nodes, wires) ? applyReference(nodes, wires) : arrangeGraph(nodes, wires, previewDirection);
  const allNodes = [...nodes.values()];
  const openingIds = [...allNodes].sort((a, b) => a.position.y - b.position.y).slice(0, 8).map(({ id }) => ({ id }));
  return { nodes: previewDirection ? allNodes.map(measurePreviewNode) : allNodes, edges, openingIds };
}
