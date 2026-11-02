import { useEffect, useMemo, useRef, useState } from 'react';
import './InfiniteSpiral.css';

const clamp = (value, min, max) => Math.min(Math.max(value, min), max);
const modulo = (value, divisor) => ((value % divisor) + divisor) % divisor;
const smoothstep = (min, max, value) => {
  const x = clamp((value - min) / (max - min || 1), 0, 1);
  return x * x * (3 - 2 * x);
};

const InfiniteSpiral = ({
  items = [],
  speed = 0.55,
  direction = 'up',
  animationMode = 'auto',
  radius = 170,
  cardWidth = 120,
  cardHeight = 120,
  verticalSpacing = 65,
  perspective = 1000,
  cardsPerTurn = 7,
  rotation = 0,
  cardTilt = 0,
  cardRadius = 12,
  centerScale = 1.25,
  edgeFade = 0.3,
  edgeBlur = 6,
  pauseOnHover = true,
  imageFit = 'cover',
  grayscale = 0,
  theme = 'dark',
  showControls = true,
  className = '',
}) => {
  const rootRef = useRef(null);
  const cardRefs = useRef([]);
  const progressRef = useRef(0);
  const targetProgressRef = useRef(0);
  const autoSpeedRef = useRef(0);
  const hoveredRef = useRef(false);
  const visibleRef = useRef(true);
  const draggingRef = useRef(false);
  const lastPointerYRef = useRef(0);
  const dragMovedRef = useRef(false);

  // Dynamic user control states overriding initial props
  const [currentSpeed, setCurrentSpeed] = useState(speed);
  const [currentDirection, setCurrentDirection] = useState(direction);
  const [isPaused, setIsPaused] = useState(false);
  const [currentMode, setCurrentMode] = useState(animationMode);

  // Sync state if incoming props change
  useEffect(() => {
    setCurrentSpeed(speed);
  }, [speed]);

  useEffect(() => {
    setCurrentDirection(direction);
  }, [direction]);

  useEffect(() => {
    setCurrentMode(animationMode);
  }, [animationMode]);

  const normalizedItems = useMemo(
    () =>
      items.map((item, index) =>
        typeof item === 'string'
          ? { src: item, alt: `Campus photo ${index + 1}`, label: `Campus photo ${index + 1}` }
          : {
              alt: item.label || item.name || `Campus photo ${index + 1}`,
              label: item.name || item.label || item.alt || `Photo ${index + 1}`,
              ...item,
            }
      ),
    [items]
  );

  useEffect(() => {
    const root = rootRef.current;
    if (!root || normalizedItems.length === 0) return;

    let frameId;
    let previousTime = performance.now();
    let bounds = root.getBoundingClientRect();
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const scrollEnabled = currentMode === 'scroll' || currentMode === 'all';
    const scrollSpeedMultiplier = Math.max(currentSpeed, 0) / 0.55;
    let lastScrollY = window.scrollY;

    const resizeObserver = new ResizeObserver(() => {
      bounds = root.getBoundingClientRect();
    });
    resizeObserver.observe(root);

    const intersectionObserver = new IntersectionObserver(
      ([entry]) => {
        visibleRef.current = entry.isIntersecting;
      },
      { threshold: 0.02 }
    );
    intersectionObserver.observe(root);

    const handleScroll = () => {
      const nextScrollY = window.scrollY;
      const scrollDelta = nextScrollY - lastScrollY;
      lastScrollY = nextScrollY;
      if (!scrollEnabled || !visibleRef.current || scrollDelta === 0) return;
      targetProgressRef.current += clamp(
        (scrollDelta * scrollSpeedMultiplier) / Math.max(verticalSpacing * 2, 1),
        -1.5,
        1.5
      );
    };
    window.addEventListener('scroll', handleScroll, { passive: true });

    const render = (time) => {
      const delta = Math.min((time - previousTime) / 1000, 0.05);
      previousTime = time;

      const autoEnabled = (currentMode === 'auto' || currentMode === 'all') && !isPaused;
      const motionPaused = draggingRef.current || (pauseOnHover && hoveredRef.current);
      const directionMultiplier = currentDirection === 'down' ? -1 : 1;
      const desiredAutoSpeed =
        autoEnabled && visibleRef.current && !reducedMotion.matches && !motionPaused
          ? currentSpeed * directionMultiplier
          : 0;
      const speedBlend = 1 - Math.exp(-delta * 7);
      autoSpeedRef.current += (desiredAutoSpeed - autoSpeedRef.current) * speedBlend;
      targetProgressRef.current += autoSpeedRef.current * delta;

      const followBlend = 1 - Math.exp(-delta * (draggingRef.current ? 22 : 11));
      progressRef.current += (targetProgressRef.current - progressRef.current) * followBlend;

      const count = normalizedItems.length;
      const half = count / 2;
      const width = Math.max(bounds.width, 1);
      const height = Math.max(bounds.height, 1);
      const fit = Math.min(1, width / (cardWidth * 2.8), height / (cardHeight * 2.35));
      const responsiveRadius = Math.min(radius, Math.max(72, width * 0.36)) * fit;
      const fadeStart = clamp(1 - edgeFade, 0, 0.98);
      const turnSize = Math.max(cardsPerTurn, 1);

      cardRefs.current.forEach((card, index) => {
        if (!card) return;
        let offset = index - progressRef.current;
        offset = modulo(offset + half, count) - half;

        const edge = Math.min(Math.abs(offset) / Math.max(half, 1), 1);
        const opacity = 1 - smoothstep(fadeStart, 1, edge);
        const focus = 1 - Math.min(Math.abs(offset) / Math.max(turnSize * 0.65, 1), 1);
        const scale = (1 + (centerScale - 1) * focus) * fit;
        const angle = offset * (360 / turnSize) + rotation;
        const angleRadians = (angle * Math.PI) / 180;
        const x = Math.sin(angleRadians) * responsiveRadius;
        const z = Math.cos(angleRadians) * responsiveRadius;
        const depthScale = clamp(perspective / Math.max(perspective - z, 1), 0.72, 1.45);
        const visualScale = scale * depthScale;
        const depth = (z / Math.max(responsiveRadius, 1) + 1) / 2;
        const blur = edgeBlur * smoothstep(0.35, 1, edge);
        card.style.transform = `translate(-50%, -50%) translate3d(${x}px, ${
          offset * verticalSpacing * fit
        }px, 0) rotateZ(${cardTilt}deg) scale(${visualScale})`;
        card.style.opacity = opacity.toFixed(3);
        card.style.filter = blur > 0.01 ? `blur(${blur.toFixed(2)}px)` : 'none';
        card.style.zIndex = String(Math.round(depth * 100000) + index);
        card.style.pointerEvents = opacity > 0.25 ? 'auto' : 'none';
      });

      frameId = requestAnimationFrame(render);
    };

    frameId = requestAnimationFrame(render);

    return () => {
      cancelAnimationFrame(frameId);
      resizeObserver.disconnect();
      intersectionObserver.disconnect();
      window.removeEventListener('scroll', handleScroll);
    };
  }, [
    normalizedItems,
    currentSpeed,
    currentDirection,
    isPaused,
    currentMode,
    radius,
    perspective,
    cardWidth,
    cardHeight,
    verticalSpacing,
    cardsPerTurn,
    rotation,
    cardTilt,
    centerScale,
    edgeFade,
    edgeBlur,
    pauseOnHover,
  ]);

  const dragEnabled = currentMode === 'drag' || currentMode === 'all';

  const rootStyle = {
    perspective: `${perspective}px`,
    '--infinite-spiral-card-width': `${cardWidth}px`,
    '--infinite-spiral-card-height': `${cardHeight}px`,
    '--infinite-spiral-card-radius': `${cardRadius}px`,
    cursor: dragEnabled ? 'grab' : 'default',
    touchAction: dragEnabled ? 'pan-x' : 'auto',
    userSelect: dragEnabled ? 'none' : 'auto',
  };

  const stopDragging = (event) => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    event.currentTarget.style.cursor = dragEnabled ? 'grab' : 'default';
  };

  return (
    <div
      ref={rootRef}
      className={`infinite-spiral infinite-spiral--${theme} ${className}`.trim()}
      style={rootStyle}
      onMouseEnter={() => {
        hoveredRef.current = true;
      }}
      onMouseLeave={() => {
        hoveredRef.current = false;
      }}
      onPointerDown={(event) => {
        if (!dragEnabled || event.button !== 0) return;
        draggingRef.current = true;
        dragMovedRef.current = false;
        lastPointerYRef.current = event.clientY;
        targetProgressRef.current = progressRef.current;
        event.currentTarget.setPointerCapture(event.pointerId);
        event.currentTarget.style.cursor = 'grabbing';
      }}
      onPointerMove={(event) => {
        if (!draggingRef.current) return;
        const pointerDelta = event.clientY - lastPointerYRef.current;
        lastPointerYRef.current = event.clientY;
        if (Math.abs(pointerDelta) > 0.5) dragMovedRef.current = true;
        targetProgressRef.current -= pointerDelta / Math.max(verticalSpacing, 1);
      }}
      onPointerUp={stopDragging}
      onPointerCancel={stopDragging}
      onClickCapture={(event) => {
        if (!dragMovedRef.current) return;
        event.preventDefault();
        event.stopPropagation();
        dragMovedRef.current = false;
      }}
    >
      {normalizedItems.length === 0 ? (
        <div className="infinite-spiral__empty">
          <div className="infinite-spiral__empty-icon">
            <svg
              width="36"
              height="36"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.75"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M3 21h18M3 10h18M5 10v11M9 10v11M15 10v11M19 10v11M12 2L2 7h20L12 2z" />
            </svg>
          </div>
          <div className="infinite-spiral__empty-title">Awaiting Campus Photography</div>
          <div className="infinite-spiral__empty-desc">
            Place campus photography (.jpg, .jpeg, .png, or .webp) into the photo directory to render in this 3D Infinite Spiral.
          </div>
          <div className="infinite-spiral__empty-code">assets/campus_photos/</div>
        </div>
      ) : (
        <div className="infinite-spiral__stage" role="list" aria-label="Infinite spiral gallery">
          {normalizedItems.map((item, index) => {
            const Card = item.href ? 'a' : 'div';
            return (
              <Card
                key={item.id ?? `${item.src}-${index}`}
                ref={(node) => {
                  cardRefs.current[index] = node;
                }}
                className="infinite-spiral__item"
                style={{ width: cardWidth, height: cardHeight, borderRadius: cardRadius }}
                href={item.href}
                target={item.target}
                rel={item.target === '_blank' ? 'noreferrer' : undefined}
                role="listitem"
                aria-label={item.label ?? item.alt}
              >
                <img
                  className="infinite-spiral__image"
                  src={item.src}
                  alt={item.alt}
                  loading={index < 8 ? 'eager' : 'lazy'}
                  draggable={false}
                  style={{
                    width: cardWidth,
                    height: cardHeight,
                    maxWidth: 'none',
                    maxHeight: 'none',
                    objectFit: imageFit,
                    filter: `grayscale(${Math.min(1, Math.max(0, grayscale))})`,
                  }}
                />
                {item.label && (
                  <div className="infinite-spiral__card-overlay">{item.label}</div>
                )}
              </Card>
            );
          })}
        </div>
      )}

      {showControls && normalizedItems.length > 0 && (
        <div className="infinite-spiral__controls">
          <button
            type="button"
            className={`infinite-spiral__btn ${isPaused ? 'infinite-spiral__btn--active' : ''}`}
            onClick={() => setIsPaused((prev) => !prev)}
            title={isPaused ? 'Resume rotation' : 'Pause rotation'}
          >
            <svg
              width="12"
              height="12"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              {isPaused ? (
                <polygon points="5 3 19 12 5 21 5 3" fill="currentColor" />
              ) : (
                <>
                  <rect x="6" y="4" width="4" height="16" fill="currentColor" />
                  <rect x="14" y="4" width="4" height="16" fill="currentColor" />
                </>
              )}
            </svg>
            <span>{isPaused ? 'Resume' : 'Pause'}</span>
          </button>

          <button
            type="button"
            className="infinite-spiral__btn"
            onClick={() =>
              setCurrentDirection((prev) => (prev === 'up' ? 'down' : 'up'))
            }
            title="Reverse direction"
          >
            <svg
              width="12"
              height="12"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <polyline points={currentDirection === 'up' ? '18 15 12 9 6 15' : '6 9 12 15 18 9'} />
            </svg>
            <span>Direction</span>
          </button>

          <button
            type="button"
            className={`infinite-spiral__btn ${currentMode === 'drag' ? 'infinite-spiral__btn--active' : ''}`}
            onClick={() =>
              setCurrentMode((prev) => (prev === 'auto' ? 'drag' : 'auto'))
            }
            title="Toggle between auto spin and manual drag"
          >
            <svg
              width="12"
              height="12"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              {currentMode === 'drag' ? (
                <path d="M18 11V6a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v0M14 10V4a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v2M10 10.5V6a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v8" />
              ) : (
                <circle cx="12" cy="12" r="9" />
              )}
            </svg>
            <span>{currentMode === 'drag' ? 'Manual Drag' : 'Auto Orbit'}</span>
          </button>

          <button
            type="button"
            className="infinite-spiral__btn"
            onClick={() => {
              const speeds = [0.25, 0.55, 0.95, 1.4];
              const nextIdx = (speeds.indexOf(currentSpeed) + 1) % speeds.length;
              setCurrentSpeed(speeds[nextIdx !== -1 ? nextIdx : 1]);
            }}
            title="Cycle speed"
          >
            <span>Speed</span>
            <span className="infinite-spiral__speed-label">{currentSpeed}x</span>
          </button>
        </div>
      )}
    </div>
  );
};

export default InfiniteSpiral;
