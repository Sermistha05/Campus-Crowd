import { useEffect, useLayoutEffect, useState, useRef } from 'react';
import InfiniteSpiral from './InfiniteSpiral';
import BranchedMenu from './BranchedMenu';
import {
  Home01Icon,
  Analytics01Icon,
  MapsLocation01Icon,
  Camera01Icon,
  Layers01Icon,
} from '@hugeicons/core-free-icons';

import photoA from './assets/Tunnel_A_Academic_Corridor.jpg';
import photoB from './assets/Tunnel_B_Student_Plaza.jpg';
import photoC from './assets/Tunnel_C_Transit_Boulevard.jpg';
import photoD from './assets/Tunnel_D_Campus_Grounds.jpeg';
import photoE from './assets/Tunnel_E_Innovation_Hall.jpg';
import photoF from './assets/Tunnel_F_Central_Walkway.jpg';
import photoG from './assets/Tunnel_G_Robo_Park.jpg';

// Helper to notify Streamlit parent window
const notifyStreamlit = (type, payload = {}) => {
  if (window.parent && window.parent !== window) {
    window.parent.postMessage(
      {
        isStreamlitMessage: true,
        type,
        ...payload,
      },
      '*'
    );
  }
};

const DEFAULT_DEMO_ITEMS = [
  {
    src: photoA,
    filename: 'Tunnel_A_Academic_Corridor.jpg',
    alt: 'Tunnel A - Academic Corridor',
    label: 'Tunnel A (Academic Corridor)',
    par: 'PAR 01',
  },
  {
    src: photoB,
    filename: 'Tunnel_B_Student_Plaza.jpg',
    alt: 'Tunnel B - Student Plaza',
    label: 'Tunnel B (Student Plaza)',
    par: 'PAR 02',
  },
  {
    src: photoC,
    filename: 'Tunnel_C_Transit_Boulevard.jpg',
    alt: 'Tunnel C - Transit Boulevard',
    label: 'Tunnel C (Transit Boulevard)',
    par: 'PAR 03',
  },
  {
    src: photoD,
    filename: 'Tunnel_D_Campus_Grounds.jpeg',
    alt: 'Tunnel D - Campus Grounds',
    label: 'Tunnel D (Campus Grounds)',
    par: 'PAR 04',
  },
  {
    src: photoE,
    filename: 'Tunnel_E_Innovation_Hall.jpg',
    alt: 'Tunnel E - Innovation Hall',
    label: 'Tunnel E (Innovation Hall)',
    par: 'PAR 05',
  },
  {
    src: photoF,
    filename: 'Tunnel_F_Central_Walkway.jpg',
    alt: 'Tunnel F - Central Walkway',
    label: 'Tunnel F (Central Walkway)',
    par: 'PAR 06',
  },
  {
    src: photoG,
    filename: 'Tunnel_G_Robo_Park.jpg',
    alt: 'Tunnel G - Robo Park',
    label: 'Tunnel G (Robo Park)',
    par: 'PAR 07',
  },
];

const NAVIGATION_ITEMS = [
  {
    label: 'Live Operations',
    children: [
      { value: 'Home', label: 'Home', icon: Home01Icon },
      { value: 'Crowd Flow & Forecasts', label: 'Crowd Flow & Forecasts', icon: Analytics01Icon },
      { value: 'Campus Map', label: 'Campus Map', icon: MapsLocation01Icon },
    ],
  },
  {
    label: 'Analytics & Systems',
    children: [
      { value: 'Visual Crowd Estimation', label: 'Visual Crowd Estimation', icon: Camera01Icon },
      { value: 'Model Evaluation', label: 'Model Evaluation', icon: Layers01Icon },
    ],
  },
];

// Proactively signal readiness immediately on script evaluation
if (typeof window !== 'undefined') {
  notifyStreamlit('streamlit:componentReady', { apiVersion: 1 });
}

export default function App() {
  const [componentArgs, setComponentArgs] = useState({
    component: 'spiral',
    items: DEFAULT_DEMO_ITEMS,
    theme: 'dark',
    active_page: 'Home',
    speed: 0.45,
    direction: 'up',
    animationMode: 'auto',
    radius: 205,
    cardWidth: 155,
    cardHeight: 195,
    verticalSpacing: 65,
    perspective: 1000,
    cardsPerTurn: 7,
    cardRadius: 16,
    centerScale: 1.25,
    edgeBlur: 5,
    edgeFade: 0.28,
    pauseOnHover: true,
    showControls: false,
  });

  const containerRef = useRef(null);

  useEffect(() => {
    // Notify Streamlit that component is mounted and ready
    notifyStreamlit('streamlit:componentReady', { apiVersion: 1 });

    const handleMessage = (event) => {
      if (!event.data) return;
      if (event.data.type === 'streamlit:render') {
        const { args } = event.data;
        if (args) {
          setComponentArgs((prev) => ({
            ...prev,
            ...args,
            theme: 'dark',
          }));
        }
      }
    };

    window.addEventListener('message', handleMessage);

    return () => {
      window.removeEventListener('message', handleMessage);
    };
  }, []);

  // Frame height reporter
  useLayoutEffect(() => {
    if (!containerRef.current) return;

    const reportHeight = () => {
      if (!containerRef.current) return;
      if (componentArgs.component === 'menu') {
        const h = Math.ceil(containerRef.current.scrollHeight) + 6;
        notifyStreamlit('streamlit:setFrameHeight', { height: Math.max(h, 240) });
      } else {
        const h = containerRef.current.offsetHeight || 520;
        notifyStreamlit('streamlit:setFrameHeight', { height: Math.max(h, 500) });
      }
    };

    reportHeight();
    const ro = new ResizeObserver(() => {
      reportHeight();
    });
    ro.observe(containerRef.current);

    const timer = setTimeout(reportHeight, 150);

    return () => {
      ro.disconnect();
      clearTimeout(timer);
    };
  }, [componentArgs.component, componentArgs.theme, componentArgs.active_page]);

  // Handle sidebar menu selection
  const handleSelectMenuItem = (value) => {
    notifyStreamlit('streamlit:setComponentValue', { value });
  };

  // 1. Sidebar Branched Menu View
  if (componentArgs.component === 'menu') {
    return (
      <div
        ref={containerRef}
        style={{
          width: '100%',
          minHeight: '80px',
          padding: '2px 0 8px 0',
          background: 'transparent',
          boxSizing: 'border-box',
          overflow: 'visible',
        }}
      >
        <BranchedMenu
          items={NAVIGATION_ITEMS}
          defaultOpen={[0, 1]}
          defaultActive={componentArgs.active_page || 'Home'}
          onSelect={handleSelectMenuItem}
          color="#f8fafc"
          accentColor="#38bdf8"
          lineColor="rgba(56, 189, 248, 0.28)"
          width={240}
          rowHeight={34}
          indent={36}
          trunk={12}
          radius={9}
          lineWidth={1.5}
          fontSize={13}
          drawDuration={320}
          foldDuration={240}
        />
      </div>
    );
  }

  // 2. Infinite Spiral View
  const hasRealIncoming =
    componentArgs.items &&
    componentArgs.items.length > 0 &&
    componentArgs.items[0]?.src &&
    !componentArgs.items[0]?.src?.includes('image/svg+xml');

  const baseItems = hasRealIncoming ? componentArgs.items : DEFAULT_DEMO_ITEMS;
  const itemsToRender = baseItems.map((item, idx) => ({
    ...item,
    fallback: DEFAULT_DEMO_ITEMS[idx % DEFAULT_DEMO_ITEMS.length]?.src,
  }));

  const handleItemClick = (item, index) => {
    const locName = item.label
      ? (item.label.includes('(') ? item.label.split('(')[0].trim() : item.label)
      : `Tunnel ${String.fromCharCode(65 + (index % 7))}`;
    notifyStreamlit('streamlit:setComponentValue', {
      value: {
        action: 'select_photo',
        photo_id: item.filename || item.id || `Tunnel_${String.fromCharCode(65 + (index % 7))}`,
        location_name: locName,
        label: item.label || locName,
        par: item.par,
        index: index,
      },
    });
  };

  return (
    <div
      ref={containerRef}
      style={{
        width: '100%',
        height: '560px',
        position: 'relative',
        background: 'transparent',
        overflow: 'hidden',
      }}
    >
      <InfiniteSpiral
        items={itemsToRender}
        speed={componentArgs.speed ?? 0.45}
        direction={componentArgs.direction ?? 'up'}
        animationMode={componentArgs.animationMode ?? 'auto'}
        radius={componentArgs.radius ?? 205}
        cardWidth={componentArgs.cardWidth ?? 155}
        cardHeight={componentArgs.cardHeight ?? 195}
        verticalSpacing={componentArgs.verticalSpacing ?? 65}
        perspective={componentArgs.perspective ?? 1000}
        cardsPerTurn={componentArgs.cardsPerTurn ?? 7}
        cardRadius={componentArgs.cardRadius ?? 16}
        centerScale={componentArgs.centerScale ?? 1.25}
        edgeBlur={componentArgs.edgeBlur ?? 5}
        edgeFade={componentArgs.edgeFade ?? 0.28}
        pauseOnHover={componentArgs.pauseOnHover ?? true}
        theme={componentArgs.theme || 'dark'}
        showControls={false}
        onItemClick={handleItemClick}
      />
    </div>
  );
}
