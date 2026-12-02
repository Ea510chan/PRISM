import { enableTeaserAutoplay } from './teaser-autoplay.js';

// Test settings in clockwise order, starting at the top of the chart.
const axes = [
    {test: 'nuScenes', range: '[0°, 30°]'},
    {test: 'nuScenes', train: 'KITTI'},
    {test: 'LaRotNuScenes', range: '(30°, 180°]'},
    {test: 'LaRotNuScenes', train: 'KITTI'},
    {test: 'KITTI', range: '[0°, 30°]'},
    {test: 'KITTI', train: 'nuScenes'},
    {test: 'LaRotKITTI', range: '(30°, 180°]'},
    {test: 'LaRotKITTI', train: 'nuScenes'},
];
const columns = axes.map(({test, train}) => train ? train + '→' + test : test);
const axisDetail = ({train, range}) => train ? 'Trained on ' + train : range;
const methods = [
    ['BUFFER', 'BUFFER', '#317ea5'],
    ['PARE', 'PARE-Net', '#648953'],
    ['GeoTransformer', 'GeoTransformer', '#d28b3c'],
    ['CoFiNet', 'CoFiNet', '#9c7b9d'],
    ['UMERegRobust', 'UMERegRobust', '#2a9692'],
    ['DFAT', 'DFAT', '#566fb0'],
    ['UGP', 'UGP', '#8768ad'],
    ['FCGF', 'FCGF', '#a66f51'],
    ['Predator', 'PREDATOR', '#9c923e'],
];

function svgElement(tag, attributes = {}, label = '') {
    const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    element.textContent = label;
    return element;
}

function position(axis, percent) {
    const angle = axis * Math.PI / 4;
    return [230 + 1.08 * percent * Math.sin(angle), 143 - 1.08 * percent * Math.cos(angle)];
}

function polygon(values, attributes) {
    const points = values.map((value, i) => position(i, value).join(',')).join(' ');
    return svgElement('polygon', {points, ...attributes});
}

async function loadScores() {
    const response = await fetch('static/data/registration-recall.csv');
    if (!response.ok) throw new Error('Radar scores unavailable');
    const [header, ...rows] = (await response.text()).trim().split(/\r?\n/);
    const fields = header.split(',');
    const indices = columns.map(name => fields.indexOf(name));
    const scores = new Map();
    for (const row of rows) {
        const cells = row.split(',');
        const values = indices.map(i => cells[i]?.trim() ? Number(cells[i]) : NaN);
        if (values.every(v => Number.isFinite(v) && v >= 0 && v <= 100)) scores.set(cells[0], values);
    }
    for (const [name] of [['PRISM'], ...methods]) {
        if (!scores.has(name)) throw new Error('Incomplete radar scores for ' + name);
    }
    return scores;
}

function drawGrid(svg) {
    svg.append(polygon(Array(8).fill(100), {fill: '#fcfcff'}));
    for (const level of [20, 40, 60, 80, 100]) {
        svg.append(polygon(Array(8).fill(level), {fill: 'none', stroke: level === 100 ? '#bec9d8' : '#e1e6ee'}));
    }
    axes.forEach((axis, i) => {
        const [x, y] = position(i, 100);
        svg.append(svgElement('line', {class: axis.train ? 'cross-axis' : 'same-axis', x1: 230, y1: 143, x2: x, y2: y}));
        const [tx, ty] = position(i, 110);
        const anchor = i === 0 || i === 4 ? 'middle' : i < 4 ? 'start' : 'end';
        const label = svgElement('text', {class: axis.train ? 'radar-axis cross-label' : 'radar-axis', x: tx, y: ty + (i === 0 ? -8 : i === 4 ? 5 : -3), 'text-anchor': anchor});
        label.append(svgElement('tspan', {x: tx}, axis.test), svgElement('tspan', {class: 'axis-detail', x: tx, dy: i === 0 ? 12 : 15}, axisDetail(axis)));
        svg.append(label);
    });
}

function drawSeries(name, values, color, ours = false) {
    const group = svgElement('g', {class: ours ? 'radar-prism' : 'radar-baseline'});
    group.append(polygon(values, {
        fill: color, 'fill-opacity': ours ? .055 : .075, stroke: color,
        'stroke-width': ours ? 2.5 : 2, 'stroke-linejoin': 'round',
    }));
    values.forEach((score, i) => {
        const [x, y] = position(i, score);
        const marker = ours
            ? svgElement('path', {transform: 'translate(' + x + ' ' + y + ')', d: 'M0 -5 1.5 -1.6 5 -1.4 2.3 1 3.1 4.7 0 2.8 -3.1 4.7 -2.3 1 -5 -1.4 -1.5 -1.6Z', fill: color})
            : svgElement('circle', {cx: x, cy: y, r: 3.6, fill: color});
        const reading = name + ' · ' + axes[i].test + ' · ' + axisDetail(axes[i]) + ' · RR ' + score.toFixed(2) + '%';
        marker.setAttribute('data-reading', reading);
        marker.append(svgElement('title', {}, reading));
        group.append(marker);
    });
    return group;
}

async function initRadar() {
    const scores = await loadScores();
    const chart = document.querySelector('#recall-chart');
    const figure = chart.closest('figure');
    const methodGroup = document.querySelector('#radar-methods');
    const reading = document.querySelector('#radar-reading');
    const details = document.querySelector('#radar-details');
    let selectedIndex = 0;
    const svg = svgElement('svg', {viewBox: '0 0 460 293', role: 'group', 'aria-labelledby': 'radar-title', 'aria-describedby': 'radar-metric radar-values'});
    const description = svgElement('desc', {id: 'radar-values'});
    svg.append(svgElement('title', {id: 'radar-title'}, 'Registration recall across eight test settings'), description);
    const prismKey = svgElement('g', {class: 'radar-key', transform: 'translate(5 15)'});
    prismKey.append(
        svgElement('line', {x1: 0, x2: 24, y1: 0, y2: 0, stroke: 'var(--prism-series)', 'stroke-width': 2.5}),
        svgElement('text', {x: 12, y: 5, 'text-anchor': 'middle', fill: 'var(--prism-series)'}, '★'),
        svgElement('text', {x: 30, y: 5}, 'PRISM (Ours)')
    );
    svg.append(prismKey);
    drawGrid(svg);
    const comparison = svgElement('g');
    svg.append(comparison, drawSeries('PRISM', scores.get('PRISM'), 'var(--prism-series)', true));
    for (const level of [20, 40, 60, 80, 100]) {
        svg.append(svgElement('text', {class: 'radar-tick', x: 225, y: 146 - 1.08 * level, 'text-anchor': 'end'}, level));
    }
    const origin = svgElement('circle', {cx: 230, cy: 143, r: 5, class: 'radar-origin', tabindex: 0,
        role: 'button', 'aria-haspopup': 'dialog', 'aria-label': 'Show recall values for all visible methods'});
    origin.append(svgElement('title', {}, 'Show recall values'));
    svg.append(origin);
    const choices = [...methods, ['all', 'All', '#535b70']];
    const buttons = choices.map(([, label, color], index) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = label;
        button.style.setProperty('--method-color', color);
        button.addEventListener('click', () => {
            showMethod(index);
        });
        methodGroup.append(button);
        return button;
    });

    function selectedMethods(index) {
        return index === methods.length ? methods : [methods[index]];
    }

    function showMethod(index) {
        const visibleMethods = selectedMethods(index);
        selectedIndex = index;
        buttons.forEach((button, i) => button.setAttribute('aria-pressed', i === index));
        reading.textContent = '';
        comparison.replaceChildren(...visibleMethods.map(([key, label, color]) => drawSeries(label, scores.get(key), color)));
        description.textContent = 'Comparing PRISM with ' + visibleMethods.map(([, label]) => label).join(', ')
            + '. Select a point for its recall or the center for the full table.';
    }

    function openValues() {
        const displayed = [['PRISM', 'PRISM (Ours)'], ...selectedMethods(selectedIndex)];
        const table = details.querySelector('table');
        table.replaceChildren();
        const header = table.createTHead().insertRow();
        for (const label of ['Test setting', ...displayed.map(([, name]) => name)]) {
            const cell = document.createElement('th');
            cell.scope = 'col';
            cell.textContent = label;
            header.append(cell);
        }
        const [sameDataset, crossDataset] = ['Same dataset', 'Cross-dataset'].map(label => {
            const body = table.createTBody();
            const heading = document.createElement('th');
            heading.scope = 'rowgroup';
            heading.colSpan = displayed.length + 1;
            heading.textContent = label;
            body.insertRow().append(heading);
            return body;
        });
        axes.forEach((axis, i) => {
            const body = axis.train ? crossDataset : sameDataset;
            const row = body.insertRow();
            const heading = document.createElement('th');
            heading.scope = 'row';
            heading.textContent = axis.test;
            const detail = document.createElement('small');
            detail.textContent = axisDetail(axis);
            heading.append(detail);
            row.append(heading);
            for (const [key] of displayed) row.insertCell().textContent = scores.get(key)[i].toFixed(2) + '%';
        });
        details.showModal();
    }
    origin.addEventListener('click', openValues);
    origin.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            openValues();
        }
    });
    svg.addEventListener('click', event => {
        const point = event.target.closest('[data-reading]');
        if (point) {
            reading.textContent = point.dataset.reading;
        }
    });
    function nextMethod() {
        showMethod((selectedIndex + 1) % choices.length);
    }

    showMethod(0);
    chart.replaceChildren(svg);
    figure.querySelector('.radar-axis-legend').hidden = false;
    document.querySelector('#radar-controls').hidden = false;
    enableTeaserAutoplay(figure, nextMethod);
}

// Keep the original plot visible if the interactive version cannot load.
initRadar().catch(error => console.warn('Using the static radar chart.', error));
