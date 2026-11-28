import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import ReactDOM from 'react-dom';
import '@xyflow/react/dist/style.css';
import App from './ui/App';
import LayerExamplePage from './ui/LayerExamplePage';
import './ui/styles.css';

const homeTitle = document.title;

function exampleFromLocation() {
  return new URLSearchParams(window.location.search).get('example');
}

function Atlas() {
  const [example, setExample] = useState(exampleFromLocation);
  const explorerScroll = useRef<number>();

  useEffect(() => {
    const onPopState = () => setExample(exampleFromLocation());
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  useLayoutEffect(() => {
    document.body.classList.toggle('example-window', example !== null);
    if (example !== null) {
      window.scrollTo(0, 0);
      return;
    }
    document.title = homeTitle;
    if (explorerScroll.current !== undefined) {
      window.scrollTo(0, explorerScroll.current);
      explorerScroll.current = undefined;
    }
  }, [example]);

  const openExample = (operation: string, href: string) => {
    explorerScroll.current = window.scrollY;
    window.history.pushState({ atlasExample: true }, '', href);
    setExample(operation);
  };

  const backToExplorer = () => {
    if (window.history.state?.atlasExample) {
      window.history.back();
      return;
    }
    const url = new URL(window.location.href);
    url.searchParams.delete('example');
    window.history.replaceState(null, '', url);
    setExample(null);
  };

  return <>
    <div hidden={example !== null}><App guided={document.body.dataset.lesson === 'viewer'} active={example === null} onOpenExample={openExample} /></div>
    {example !== null && <LayerExamplePage key={example} operation={example} onBack={backToExplorer} />}
  </>;
}

ReactDOM.render(
  <React.StrictMode><Atlas /></React.StrictMode>,
  document.getElementById('root'),
);
