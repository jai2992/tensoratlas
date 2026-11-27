import React, { useState } from 'react';
import type { ReactNode } from 'react';

export default function FloatingPanel({ id, title, className, children, minimized, onMinimizedChange, defaultMinimized = false, restoreIcon }: {
  id: string;
  title: string;
  className: string;
  children: ReactNode;
  minimized?: boolean;
  onMinimizedChange?: (minimized: boolean) => void;
  defaultMinimized?: boolean;
  restoreIcon?: ReactNode;
}) {
  const [localMinimized, setLocalMinimized] = useState(defaultMinimized);
  const collapsed = minimized ?? localMinimized;
  const action = `${collapsed ? 'Maximize' : 'Minimize'} ${title}`;
  return <section className={`workspace-float ${className}${collapsed ? ' is-minimized' : ''}`} aria-label={title}>
    <button
      className="workspace-float-toggle"
      type="button"
      aria-label={action}
      title={action}
      aria-expanded={!collapsed}
      aria-controls={id}
      onClick={() => {
        if (onMinimizedChange) onMinimizedChange(!collapsed);
        else setLocalMinimized(!collapsed);
      }}
    >
      {collapsed && restoreIcon ? restoreIcon : <>
        <span className="workspace-float-icon" aria-hidden="true" />
        {collapsed && <span>{title}</span>}
      </>}
    </button>
    <div className="workspace-float-body" id={id} hidden={collapsed}>{children}</div>
  </section>;
}
