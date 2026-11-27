import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  Background,
  BackgroundVariant,
  BaseEdge,
  Controls,
  EdgeLabelRenderer,
  Handle,
  getNodesBounds,
  getViewportForBounds,
  MarkerType,
  MiniMap,
  Position,
  ReactFlow,
  ReactFlowProvider,
  useEdgesState,
  useNodesInitialized,
  useNodesState,
  useReactFlow,
} from '@xyflow/react';
import type { EdgeProps, NodeProps } from '@xyflow/react';
import type { ReactNode } from 'react';
import type { ModelGraph, ModelNode } from '../types';
import { formatShape } from '../math/conv';
import FloatingPanel from './FloatingPanel';
import { operatorTone } from './operatorAppearance';
import { layoutSelectedEdgeLabels } from './edgeLabelLayout';
import { layoutGraph, shortTensorName } from './graphLayout';
import type { FlowEdge, FlowNode, GraphLayout } from './graphLayout';

const FLOW_MIN_ZOOM = 0.005;
const focusOptions = { padding: 0.55, minZoom: 0.55, maxZoom: 1.35, duration: 450 };
const graphKeyboardLabels = {
  'node.a11yDescription.keyboardDisabled': 'Press Enter or Space to select a node. Press Escape to clear the selection.',
  'edge.a11yDescription.default': 'Press Enter or Space to select a connection. Press Escape to clear the selection.',
};

function TensorFlowNode({ data, selected }: NodeProps<FlowNode>) {
  const tone = data.kind === 'operator' ? operatorTone(data.opType) : data.kind;
  return <div className={`atlas-flow-node ${tone}${data.parameters.length ? ' has-parameters' : ''}${selected ? ' is-selected' : ''}`} title={data.title} aria-label={data.title}>
    {data.ports.map(({ id, type, side, offset }) => <Handle
      key={`${id}-${type}`}
      type={type}
      id={id}
      position={side}
      style={side === Position.Top || side === Position.Bottom ? { left: `${offset}%` } : { top: `${offset}%` }}
    />)}
    <div className="atlas-flow-node-title">{data.kind === 'operator' ? data.opType : data.title}</div>
    {data.parameters.length > 0 && <div className="atlas-flow-node-params">
      {data.parameters.map(({ name, text }) => <span key={name} title={name}>{text}</span>)}
    </div>}
  </div>;
}

function TensorFlowEdge({ sourceX, sourceY, targetX, targetY, markerEnd, style, selected, data }: EdgeProps<FlowEdge>) {
  if (!data) return null;
  const first = data.points[0];
  const last = data.points[data.points.length - 1];
  const sourceShift = { x: sourceX - first.x, y: sourceY - first.y };
  const targetShift = { x: targetX - last.x, y: targetY - last.y };
  const moveAlongRoute = (point: { x: number; y: number }, fraction: number) => ({
    x: point.x + sourceShift.x * (1 - fraction) + targetShift.x * fraction,
    y: point.y + sourceShift.y * (1 - fraction) + targetShift.y * fraction,
  });
  // Intermediate route points stay in graph coordinates as the viewport changes.
  const path = data.points.map((point, index) => {
    const { x, y } = moveAlongRoute(point, index / (data.points.length - 1));
    return `${index === 0 ? 'M' : 'L'} ${x},${y}`;
  }).join(' ');
  const placement = data.labelPlacement;
  const label = placement?.box ?? moveAlongRoute(data.label, 0.5);
  const position = `translate(${label.x}px, ${label.y}px)`;
  const transform = placement ? position : `${position} translate(${data.labelSide === 'start' ? '0%' : '-50%'}, -50%)`;
  return <>
    <BaseEdge path={path} markerEnd={markerEnd} style={style} />
    {placement && <line className="atlas-edge-label-leader" x1={placement.anchor.x} y1={placement.anchor.y} x2={placement.connector.x} y2={placement.connector.y} />}
    {(selected || placement) && <EdgeLabelRenderer>
      <div className="atlas-edge-label nodrag nopan" style={{ transform, width: placement?.box.width }}>
        {data.tensors.map(({ name, shape }) => <div key={name}><strong>{shortTensorName(name)}</strong><span>{formatShape(shape)}</span></div>)}
      </div>
    </EdgeLabelRenderer>}
  </>;
}

const nodeTypes = { atlasNode: TensorFlowNode };
const edgeTypes = { tensor: TensorFlowEdge };

function FlowCanvas({ model, largeGraph, selectedId, visibleNodeIds, focusRequest, onSelect }: {
  model: GraphLayout;
  largeGraph: boolean;
  selectedId: number | null;
  visibleNodeIds: Set<number>;
  focusRequest: { nodeId: number; nonce: number };
  onSelect: (node: ModelNode) => void;
}) {
  const [nodes, setNodes, onNodesChange] = useNodesState<FlowNode>(model.nodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState<FlowEdge>(model.edges);
  const { fitView } = useReactFlow<FlowNode, FlowEdge>();
  const nodesInitialized = useNodesInitialized();
  const selectedNodeId = selectedId === null ? undefined : `operator-${selectedId}`;
  const labelPlacements = useMemo(() => selectedNodeId ? layoutSelectedEdgeLabels(model, selectedNodeId) : null, [model, selectedNodeId]);

  useEffect(() => { setNodes(model.nodes); setEdges(model.edges); }, [model, setNodes, setEdges]);
  useEffect(() => {
    if (!nodesInitialized || !model.nodes.length) return;
    const frame = window.requestAnimationFrame(() => {
      void fitView({ nodes: largeGraph ? model.openingIds : undefined, padding: 0.18, minZoom: FLOW_MIN_ZOOM, maxZoom: 1, duration: 350 });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [fitView, model, largeGraph, nodesInitialized]);
  useEffect(() => {
    const visibleNodes = new Set(model.nodes.filter(({ data }) => !data.modelNode || visibleNodeIds.has(data.modelNode.id)).map(({ id }) => id));
    setNodes((current) => current.map((node) => ({
      ...node, selected: node.id === selectedNodeId, style: { ...node.style, opacity: visibleNodes.has(node.id) ? 1 : 0.18 },
    })));
    setEdges((current) => current.map((edge) => {
      const labelPlacement = labelPlacements?.get(edge.id);
      const color = labelPlacement ? 'var(--accent-bright)' : 'var(--wire)';
      return {
        ...edge,
        data: edge.data && { ...edge.data, labelPlacement },
        style: { stroke: color, strokeWidth: labelPlacement ? 1.9 : 1.25, opacity: visibleNodes.has(edge.source) && visibleNodes.has(edge.target) ? 1 : 0.12 },
        markerEnd: { type: MarkerType.ArrowClosed, color },
      };
    }));
  }, [selectedNodeId, labelPlacements, visibleNodeIds, model.nodes, setNodes, setEdges]);
  useEffect(() => {
    if (focusRequest.nonce === 0 || focusRequest.nodeId < 0) return;
    const timer = window.setTimeout(() => {
      void fitView({ ...focusOptions, nodes: [{ id: `operator-${focusRequest.nodeId}` }] });
    }, 80);
    return () => window.clearTimeout(timer);
  }, [focusRequest, fitView]);

  return <ReactFlow
    nodes={nodes}
    edges={edges}
    nodeTypes={nodeTypes}
    edgeTypes={edgeTypes}
    onNodesChange={onNodesChange}
    onEdgesChange={onEdgesChange}
    onNodeClick={(_event, node) => { if (node.data.modelNode) onSelect(node.data.modelNode); }}
    nodesDraggable={false}
    nodesConnectable={false}
    edgesReconnectable={false}
    deleteKeyCode={null}
    ariaLabelConfig={graphKeyboardLabels}
    elementsSelectable
    fitViewOptions={{ padding: 0.15, minZoom: FLOW_MIN_ZOOM, maxZoom: 1 }}
    minZoom={FLOW_MIN_ZOOM}
    maxZoom={2}
    onlyRenderVisibleElements={model.nodes.length > 800}
    defaultEdgeOptions={{ type: 'tensor', markerEnd: { type: MarkerType.ArrowClosed, color: 'var(--wire)' } }}
    proOptions={{ hideAttribution: true }}
  >
    <Background variant={BackgroundVariant.Dots} gap={24} size={1} color="var(--grid-line)" />
    <Controls showInteractive={false} showFitView={false} orientation="horizontal" position="bottom-right" />
    <MiniMap pannable zoomable position="bottom-left" nodeColor={(node) => {
      const data = node.data as FlowNode['data'];
      if (data.kind === 'input') return '#58bac5';
      if (data.kind === 'output') return '#d1a0c2';
      return data.opType === 'Conv' ? 'var(--accent-action)' : data.opType === 'Add' ? '#d9a75d' : '#4d94a6';
    }} maskColor="var(--canvas-mask)" maskStrokeColor="var(--accent-bright)" maskStrokeWidth={1} />
  </ReactFlow>;
}

const narrowSampleQuery = '(max-width: 930px)';
const sampleMinZoom = 0.25;
const sampleFitOptions = { padding: { top: '16px', right: '16px', bottom: '58px', left: '16px' }, maxZoom: 1.25 } as const;

export function SampleGraphPreview({ graph, active }: { graph: ModelGraph; active: boolean }) {
  const [selected, setSelected] = useState(graph.nodes[0]);
  const [vertical, setVertical] = useState(() => window.matchMedia(narrowSampleQuery).matches);
  useEffect(() => {
    const query = window.matchMedia(narrowSampleQuery);
    const updateDirection = () => setVertical(query.matches);
    query.addEventListener('change', updateDirection);
    return () => query.removeEventListener('change', updateDirection);
  }, []);

  const canvasRef = useRef<HTMLDivElement>(null);
  const [canvasSize, setCanvasSize] = useState({ width: 0, height: 0 });
  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    if (!active || !canvas) return;
    const measure = () => {
      const { clientWidth: width, clientHeight: height } = canvas;
      if (!width || !height) return;
      setCanvasSize((size) => size.width === width && size.height === height ? size : { width, height });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [active]);

  const layout = useMemo(() => layoutGraph(graph, vertical ? 'TB' : 'LR'), [graph, vertical]);
  const bounds = useMemo(() => getNodesBounds(layout.nodes), [layout]);
  const nodes = useMemo(() => layout.nodes.map((node) => ({
    ...node,
    ariaLabel: node.data.title,
    focusable: Boolean(node.data.modelNode),
    selectable: Boolean(node.data.modelNode),
    selected: node.data.modelNode?.id === selected.id,
  })), [layout, selected.id]);
  const selectedId = `operator-${selected.id}`;
  const edges = useMemo(() => layout.edges.map((edge) => {
    const connected = edge.source === selectedId || edge.target === selectedId;
    const color = connected ? 'var(--accent-bright)' : 'var(--wire)';
    return {
      ...edge,
      selectable: false,
      style: { stroke: color, strokeWidth: connected ? 2 : 1.25 },
      markerEnd: { type: MarkerType.ArrowClosed, color },
    };
  }), [layout, selectedId]);

  const { width, height } = canvasSize;
  // Fit the known layout against the actual canvas, before React Flow paints it.
  const fittedViewport = useMemo(() => width && height
    ? getViewportForBounds(bounds, width, height, sampleMinZoom, sampleFitOptions.maxZoom, sampleFitOptions.padding)
    : undefined, [bounds, width, height]);
  const [viewportOverride, setViewportOverride] = useState<{
    fit: typeof fittedViewport;
    viewport: NonNullable<typeof fittedViewport>;
  }>();
  const viewport = viewportOverride?.fit === fittedViewport ? viewportOverride?.viewport : fittedViewport;

  return <>
    <div className="landing-sample-canvas" ref={canvasRef}>
      {active && fittedViewport && <ReactFlow<FlowNode, FlowEdge>
        width={width}
        height={height}
        defaultViewport={fittedViewport}
        viewport={viewport}
        onViewportChange={(next) => setViewportOverride({ fit: fittedViewport, viewport: next })}
        aria-label="Sample CNN graph"
        ariaLabelConfig={{ 'node.a11yDescription.keyboardDisabled': 'Press Enter or Space to inspect this operator.' }}
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onNodesChange={(changes) => {
          const node = nodes.find(({ id }) =>
            changes.some((change) => change.type === 'select' && change.selected && change.id === id),
          )?.data.modelNode;
          if (node) setSelected(node);
        }}
        nodesDraggable={false}
        nodesConnectable={false}
        edgesFocusable={false}
        edgesReconnectable={false}
        deleteKeyCode={null}
        minZoom={sampleMinZoom}
        maxZoom={2}
        zoomOnScroll={false}
        zoomOnDoubleClick={false}
        zoomOnPinch={!vertical}
        preventScrolling={false}
        panOnDrag={!vertical}
        proOptions={{ hideAttribution: true }}
      >
        <Background variant={BackgroundVariant.Dots} gap={18} size={1} color="var(--grid-line)" />
        <Controls showInteractive={false} orientation="horizontal" position="bottom-right" fitViewOptions={sampleFitOptions} />
      </ReactFlow>}
    </div>
    <dl className="landing-sample-details" aria-live="polite">
      <div><dt>Operator</dt><dd>{selected.opType} <code>{selected.name}</code></dd></div>
      <div><dt>Input shape</dt><dd><code>{formatShape(selected.inputShapes[0])}</code></dd></div>
      <div><dt>Output shape</dt><dd><code>{formatShape(selected.outputShapes[0])}</code></dd></div>
    </dl>
  </>;
}

function GraphFlowToolbar({ selectedId }: { selectedId: number | null }) {
  const { fitView } = useReactFlow<FlowNode, FlowEdge>();
  return <FloatingPanel id="workspace-graph-tools" title="Graph view" className="workspace-float-graph-tools">
    <div className="graph-react-flow-toolbar">
      <button className="graph-action" onClick={() => { void fitView({ padding: 0.12, minZoom: FLOW_MIN_ZOOM, maxZoom: 1, duration: 500 }); }}>Fit all</button>
      <button className="graph-action emphasis" disabled={selectedId === null} onClick={() => {
        if (selectedId !== null) void fitView({ ...focusOptions, nodes: [{ id: `operator-${selectedId}` }] });
      }}>Focus selected</button>
    </div>
  </FloatingPanel>;
}

export default function ModelGraphCanvas({ graph, selectedId, visibleNodeIds, focusRequest, onSelect, inspector }: {
  graph: ModelGraph;
  selectedId: number | null;
  visibleNodeIds: Set<number>;
  focusRequest: { nodeId: number; nonce: number };
  onSelect: (node: ModelNode) => void;
  inspector: ReactNode;
}) {
  const model = useMemo(() => layoutGraph(graph), [graph]);
  const largeGraph = model.nodes.length > 120 || model.nodes.some((node) => node.position.y > 5000);
  return <ReactFlowProvider><div className="graph-react-flow-host">
    <div className="graph-react-flow-stage"><FlowCanvas model={model} largeGraph={largeGraph} selectedId={selectedId} visibleNodeIds={visibleNodeIds} focusRequest={focusRequest} onSelect={onSelect} /></div>
    <div className="workspace-float-stack workspace-float-stack-right">
      <GraphFlowToolbar selectedId={selectedId} />
      {inspector}
    </div>
  </div></ReactFlowProvider>;
}
