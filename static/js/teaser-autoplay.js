// Each teaser starts a fresh three-second interval when the reader leaves it.
export function enableTeaserAutoplay(figure, advance) {
    const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
    let visible = false;
    let hovered = matchMedia('(any-hover: hover)').matches && figure.matches(':hover');
    let keyboardFocus = false;
    const pressedPointers = new Set();
    let timer;

    function schedule() {
        clearInterval(timer);
        if (visible && !document.hidden && !reducedMotion.matches && !hovered && !keyboardFocus
            && !pressedPointers.size && !figure.querySelector('dialog[open]')) {
            timer = setInterval(advance, 3000);
        }
    }

    figure.addEventListener('pointerenter', event => {
        if (event.pointerType === 'mouse') {
            hovered = true;
            schedule();
        }
    });
    figure.addEventListener('pointerleave', event => {
        if (event.pointerType === 'mouse') {
            hovered = false;
            keyboardFocus = false;
            schedule();
        }
    });
    figure.addEventListener('pointerdown', event => {
        pressedPointers.add(event.pointerId);
        keyboardFocus = false;
        schedule();
    });
    function release(event) {
        if (pressedPointers.delete(event.pointerId)) schedule();
    }
    window.addEventListener('pointerup', release, true);
    window.addEventListener('pointercancel', release, true);

    figure.addEventListener('focusin', event => {
        keyboardFocus = event.target.matches(':focus-visible');
        schedule();
    });
    figure.addEventListener('keydown', () => {
        keyboardFocus = true;
        schedule();
    });
    figure.addEventListener('focusout', event => {
        if (!figure.contains(event.relatedTarget)) {
            keyboardFocus = false;
            schedule();
        }
    });
    figure.addEventListener('click', schedule);
    figure.addEventListener('close', schedule, true);
    document.addEventListener('visibilitychange', schedule);
    reducedMotion.addEventListener('change', schedule);
    new IntersectionObserver(([entry]) => {
        visible = entry.isIntersecting;
        figure.classList.toggle('teaser-in-view', visible);
        schedule();
    }).observe(figure);
}
