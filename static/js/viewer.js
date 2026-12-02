import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const grid = document.getElementById('viewer');
const sceneButtons = document.getElementById('scene-buttons');
const status = document.getElementById('viewer-status');
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 5000);
camera.up.set(0, 0, 1);
const target = new THREE.Vector3();
const renderSize = new THREE.Vector2();
const theme = getComputedStyle(grid);
const refMaterial = new THREE.PointsMaterial({ color: theme.getPropertyValue('--cloud-reference').trim(), size: 1.4, sizeAttenuation: false });
const srcMaterial = new THREE.PointsMaterial({ color: theme.getPropertyValue('--cloud-source').trim(), size: 1.4, sizeAttenuation: false });

let renderer;
let panels = [];
let source;
let activeLoad;
let renderPending = false;
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const activeControls = new Set();
let viewerVisible = false;
let previousFrame = null;
let resumeTimer = null;

// Each panel uses the same camera, orbit target and GPU buffers. Only the
// source pose and the viewport change between draws.
function render(time) {
    renderPending = false;
    if (!panels.length) return;
    const rotate = viewerVisible && !document.hidden && !reducedMotion.matches
        && !activeControls.size && resumeTimer === null;
    if (rotate) {
        const controls = panels[0].controls;
        controls.autoRotate = true;
        controls.update(previousFrame === null ? 0 : Math.min((time - previousFrame) / 1000, 0.1));
        controls.autoRotate = false;
        scheduleRender();
    }
    previousFrame = rotate ? time : null;
    const bounds = grid.getBoundingClientRect();
    renderer.getSize(renderSize);
    if (renderSize.x !== bounds.width || renderSize.y !== bounds.height) {
        renderer.setSize(bounds.width, bounds.height, false);
    }
    renderer.setScissorTest(false);
    renderer.clear();
    renderer.setScissorTest(true);
    for (const { view, pose } of panels) {
        const rect = view.getBoundingClientRect();
        const x = rect.left - bounds.left;
        const y = bounds.bottom - rect.bottom;
        renderer.setViewport(x, y, rect.width, rect.height);
        renderer.setScissor(x, y, rect.width, rect.height);
        camera.aspect = rect.width / rect.height;
        camera.updateProjectionMatrix();
        source.matrix.copy(pose);
        source.matrixWorldNeedsUpdate = true;
        renderer.render(scene, camera);
    }
}

function scheduleRender() {
    if (renderPending) return;
    renderPending = true;
    requestAnimationFrame(render);
}

async function loadCloud(asset, signal) {
    const response = await fetch(asset.url, { signal });
    if (!response.ok) throw new Error(`${asset.url} (HTTP ${response.status})`);
    const bytes = await response.arrayBuffer();
    if (bytes.byteLength !== asset.count * 3 * 4) {
        throw new Error(`Unexpected point count in ${asset.url}`);
    }
    return new Float32Array(bytes);
}

function makePoints(positions, material) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const points = new THREE.Points(geometry, material);
    points.matrixAutoUpdate = false;
    return points;
}

function errorMetrics(error) {
    const metrics = document.createElement('dl');
    metrics.className = 'panel-metrics';
    for (const [label, name, value] of [
        ['RRE', 'Relative rotation error', error.rre_deg.toFixed(2) + '°'],
        ['RTE', 'Relative translation error', error.rte_cm.toFixed(1) + ' cm'],
    ]) {
        const metric = document.createElement('div');
        const term = document.createElement('dt');
        term.textContent = label;
        term.title = name;
        const reading = document.createElement('dd');
        reading.textContent = value;
        metric.append(term, reading);
        metrics.append(metric);
    }
    return metrics;
}

function addPanel(name, pose, description) {
    const figure = document.createElement('figure');
    figure.className = 'method-panel';
    const view = document.createElement('div');
    view.className = 'method-view';
    const caption = document.createElement('figcaption');
    const title = document.createElement('span');
    title.className = 'panel-name';
    title.textContent = name;
    caption.append(title, description);
    figure.append(view, caption);
    grid.appendChild(figure);

    const controls = new OrbitControls(camera, view);
    controls.target = target;
    controls.autoRotateSpeed = 1;
    controls.addEventListener('change', scheduleRender);
    controls.addEventListener('start', () => {
        activeControls.add(controls);
        clearTimeout(resumeTimer);
        resumeTimer = null;
        previousFrame = null;
    });
    controls.addEventListener('end', () => {
        activeControls.delete(controls);
        if (!activeControls.size) {
            clearTimeout(resumeTimer);
            resumeTimer = setTimeout(() => {
                resumeTimer = null;
                scheduleRender();
            }, 1500);
        }
    });
    return { view, controls, pose };
}

function clearScene() {
    clearTimeout(resumeTimer);
    resumeTimer = null;
    previousFrame = null;
    activeControls.clear();
    for (const panel of panels) panel.controls.dispose();
    panels = [];
    for (const points of [...scene.children]) {
        scene.remove(points);
        points.geometry.dispose();
    }
    grid.replaceChildren(renderer.domElement);
}

async function showScene(entry, label) {
    activeLoad?.abort();
    activeLoad = new AbortController();
    const { signal } = activeLoad;
    clearScene();
    status.textContent = `Loading ${label}…`;
    try {
        const [ref, src] = await Promise.all([loadCloud(entry.ref, signal), loadCloud(entry.src, signal)]);
        if (signal.aborted) return;
        const reference = makePoints(ref, refMaterial);
        source = makePoints(src, srcMaterial);
        scene.add(reference, source);
        panels.push(addPanel(`Input (${entry.gt_rotation_deg.toFixed(2)}°)`,
            new THREE.Matrix4(), 'Source and reference before registration'));
        for (const [name, transform] of Object.entries(entry.transforms)) {
            const error = entry.errors[name];
            const description = error ? errorMetrics(error) : 'Reference pose';
            const label = name === 'PRISM' ? 'PRISM (Ours)' : name;
            panels.push(addPanel(label, new THREE.Matrix4().set(...transform), description));
        }

        reference.geometry.computeBoundingSphere();
        const { center, radius } = reference.geometry.boundingSphere;
        target.copy(center);
        camera.position.set(-0.65, -1, 0.85).normalize().multiplyScalar(radius * 1.65).add(center);
        camera.near = radius / 1000;
        camera.far = radius * 50;
        panels[0].controls.update();
        status.textContent = '';
        scheduleRender();
    } catch (error) {
        if (signal.aborted) return;
        console.error(error);
        status.textContent = `Could not load ${label}. Select it again to retry.`;
    }
}

async function init() {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setClearColor(0xffffff, 0);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.domElement.setAttribute('aria-hidden', 'true');
    new ResizeObserver(scheduleRender).observe(grid);
    new IntersectionObserver(([entry]) => {
        viewerVisible = entry.isIntersecting;
        previousFrame = null;
        scheduleRender();
    }).observe(grid);
    reducedMotion.addEventListener('change', scheduleRender);
    document.addEventListener('visibilitychange', () => {
        previousFrame = null;
        scheduleRender();
    });
    const response = await fetch('static/pointclouds/scenes.json');
    if (!response.ok) throw new Error(`Scene index (HTTP ${response.status})`);
    const entries = await response.json();
    if (!entries.length) throw new Error('No examples in scene index');
    function selectScene(index) {
        const buttons = sceneButtons.children;
        for (const button of buttons) {
            button.setAttribute('aria-pressed', String(button === buttons[index]));
        }
        return showScene(entries[index], buttons[index].textContent);
    }
    entries.forEach((entry, index) => {
        const button = document.createElement('button');
        button.type = 'button';
        const angle = document.createElement('strong');
        angle.textContent = `(${entry.gt_rotation_deg.toFixed(2)}°)`;
        button.append(`Scene ${index + 1} `, angle);
        button.addEventListener('click', () => {
            history.replaceState(null, '', '#scene=' + (index + 1));
            if (button.getAttribute('aria-pressed') !== 'true' || !panels.length) selectScene(index);
        });
        sceneButtons.appendChild(button);
    });
    const requested = new URLSearchParams(window.location.hash.slice(1)).get('scene');
    const index = entries.findIndex((entry, i) => String(i + 1) === requested || entry.id === requested);
    await selectScene(Math.max(0, index));
}

init().catch(error => {
    status.textContent = `Could not open the point cloud viewer: ${error.message}`;
});
