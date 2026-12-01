import { useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import './Carousel.css';

interface CarouselProps {
  label: string; // what the slides are, for screen readers, e.g. "Strong match occupations"
  count: number; // number of slides in children
  children: ReactNode;
}

interface View {
  first: number; // 1-based index of the first fully visible slide
  last: number;
  atStart: boolean;
  atEnd: boolean;
}

/**
 * A horizontal row of slides that shows a few at a time. Built on native scrolling with scroll snap, so
 * swiping, trackpads and keyboard arrows (when the track is focused) work without extra code; the buttons
 * just scroll by one view.
 */
export default function Carousel({ label, count, children }: CarouselProps) {
  const trackRef = useRef<HTMLDivElement>(null);
  const [view, setView] = useState<View>({ first: 1, last: count, atStart: true, atEnd: true });

  // measure which slides are in view; runs on scroll and whenever the track's size changes
  useEffect(() => {
    const track = trackRef.current;
    if (!track) return;

    const measure = () => {
      const slide = track.firstElementChild as HTMLElement | null;
      const gap = parseFloat(getComputedStyle(track).columnGap) || 0;
      const step = slide ? slide.offsetWidth + gap : track.clientWidth;
      const first = Math.round(track.scrollLeft / step) + 1;
      const perView = Math.max(1, Math.floor((track.clientWidth + gap) / step));
      setView({
        first: Math.min(first, count),
        last: Math.min(first + perView - 1, count),
        atStart: track.scrollLeft <= 1,
        atEnd: track.scrollLeft + track.clientWidth >= track.scrollWidth - 1,
      });
    };

    const observer = new ResizeObserver(measure); // also fires once right away
    observer.observe(track);
    track.addEventListener('scroll', measure, { passive: true });
    return () => {
      observer.disconnect();
      track.removeEventListener('scroll', measure);
    };
  }, [count]);

  const scrollByView = (direction: 1 | -1) => {
    const track = trackRef.current;
    if (!track) return;
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    track.scrollBy({ left: direction * track.clientWidth, behavior: reduceMotion ? 'auto' : 'smooth' });
  };

  const everythingFits = view.atStart && view.atEnd;

  return (
    <section className="carousel" aria-roledescription="carousel" aria-label={label}>
      {!everythingFits && (
        <div className="carousel-controls">
          <span className="carousel-position" aria-live="polite">
            {view.first === view.last ? view.first : `${view.first}–${view.last}`} of {count}
          </span>

          <div className="carousel-buttons">
            <button
              type="button"
              className="carousel-button"
              onClick={() => scrollByView(-1)}
              disabled={view.atStart}
              aria-label="Show previous"
            >
              ‹
            </button>

            <button
              type="button"
              className="carousel-button"
              onClick={() => scrollByView(1)}
              disabled={view.atEnd}
              aria-label="Show next"
            >
              ›
            </button>
          </div>
        </div>
      )}

      <div className="carousel-track" ref={trackRef} tabIndex={everythingFits ? undefined : 0}>
        {children}
      </div>
    </section>
  );
}
