// Puts the model railway into the home page: engrave.js draws, railway.js is the drawing.
// Both come from the author's site, https://github.com/inboxpraveen/inboxpraveen.github.io
(function () {
    const host = document.querySelector('.railway');
    if (!host) return;
    if (!window.WebGL2RenderingContext) { host.remove(); return; }
    const here = document.currentScript.src;
    const load = (name) => new Promise((done, fail) => {
        const s = document.createElement('script');
        s.src = new URL(name, here).href; s.onload = done; s.onerror = () => fail(new Error(name + ' did not load'));
        document.head.appendChild(s);
    });
    const el = (tag, className, text) => { const e = document.createElement(tag); if (className) e.className = className; if (text) e.textContent = text; return e; };

    let colours = null;
    const dark = () => document.body.dataset.mdColorScheme === 'slate';
    function palette() {
        if (colours) return colours;
        const probe = host.appendChild(el('i')), read = (name) => {
            probe.style.color = 'var(' + name + ')';
            return getComputedStyle(probe).color.match(/[\d.]+/g).slice(0, 3).map((c) => c / 255);
        };
        colours = { paper: read('--plate'), ink: read('--ink'), spot: read('--spot'), tint: read('--plate-2'), dark: dark() };
        colours.deep = colours.dark ? colours.paper : colours.ink;
        probe.remove();
        return colours;
    }

    function panel(plate, stage) {
        const note = el('p', 'railway-note'), controls = el('div', 'railway-controls');
        note.setAttribute('role', 'status'); note.setAttribute('aria-live', 'off');
        for (const c of plate.controls) {
            const b = el('button', 'md-button', c.label); b.type = 'button';
            b.addEventListener('click', () => { c.run(stage, b); stage.kick(); });
            controls.append(b);
        }
        const still = window.matchMedia('(prefers-reduced-motion: reduce)'), pause = el('button', 'md-button');
        const label = () => { pause.hidden = still.matches; pause.textContent = Engrave.paused ? 'Play' : 'Pause'; };
        pause.type = 'button'; label();
        pause.addEventListener('click', () => { Engrave.paused = !Engrave.paused; label(); });
        still.addEventListener('change', label); document.addEventListener('drawingspaused', label);
        controls.append(pause);
        let quiet;
        stage.opts.onnote = (text) => { note.textContent = text; };
        // Read the caption aloud after a visitor acts, not each time the drawing moves on by itself.
        stage.opts.onkick = () => { note.setAttribute('aria-live', 'polite'); clearTimeout(quiet); quiet = setTimeout(() => note.setAttribute('aria-live', 'off'), 12000); };
        host.append(note, controls);
    }

    load('engrave.js').then(() => load('railway.js')).then(() => {
        const plate = Engrave.plates.thinkless, box = el('div', 'railway-stage'), canvas = el('canvas');
        canvas.setAttribute('role', 'img'); canvas.setAttribute('aria-label', plate.title);
        box.append(canvas); host.append(box);
        const stage = Engrave.stage(canvas, plate, { palette, animate: 'always', zone: canvas, orbit: 1, spacing: 4.4 });
        if (!stage) throw new Error('WebGL 2 is not available');
        panel(plate, stage);
        new MutationObserver(() => { colours = null; Engrave.refresh(); }).observe(document.body, { attributeFilter: ['data-md-color-scheme'] });
    }).catch((error) => { console.warn(error.message); host.remove(); });
})();
