import { enableTeaserAutoplay } from './teaser-autoplay.js';

const table = document.querySelector('#benchmark-fallback table');
const rows = Array.from(table.tBodies[0].rows);
const ranges = rows.map(row => row.cells[0].textContent);
const distributions = new Map();
for (const header of Array.from(table.tHead.rows[0].cells).slice(1)) {
    const shares = rows.map(row => parseFloat(row.cells[header.cellIndex].textContent));
    distributions.set(header.textContent, shares);
}

const explorer = document.querySelector('#benchmark-explorer');
const datasetButtons = explorer.querySelectorAll('[data-dataset]');
const template = document.querySelector('#benchmark-card');
const pair = explorer.querySelector('.benchmark-pair');
const cards = ['Standard', 'Large rotation'].map(split => {
    const card = template.content.firstElementChild.cloneNode(true);
    card.querySelector('.benchmark-split').textContent = split;
    const bar = card.querySelector('.benchmark-bar');
    ranges.forEach((label, i) => {
        const segment = document.createElement('button');
        segment.type = 'button';
        segment.textContent = label;
        segment.addEventListener('pointerenter', event => {
            if (event.pointerType !== 'mouse') return;
            previewRange = i;
            render();
        });
        segment.addEventListener('pointerleave', () => {
            if (previewRange === null) return;
            previewRange = null;
            render();
        });
        segment.addEventListener('click', () => {
            range = i;
            previewRange = null;
            render();
        });
        bar.append(segment);
    });
    pair.append(card);
    return card;
});

const datasets = Array.from(datasetButtons, button => button.dataset.dataset);
let dataset = datasets[0];
let range = ranges.length - 1;
let previewRange = null;

function render(announce = true) {
    const active = previewRange ?? range;
    datasetButtons.forEach(button => button.setAttribute('aria-pressed', button.dataset.dataset === dataset));
    const summary = cards.map((card, split) => {
        const name = split === 0 ? dataset : (dataset === 'KITTI' ? 'LaRotKITTI' : 'LaRotNuScenes');
        const values = distributions.get(name);
        card.querySelector('h3').textContent = name;
        const image = card.querySelector('img');
        const imagePath = 'static/images/benchmark-' + name.toLowerCase() + '.webp';
        if (image.getAttribute('src') !== imagePath) {
            image.alt = 'Example scan pair from ' + name;
            image.src = imagePath;
        }
        const bar = card.querySelector('.benchmark-bar');
        bar.setAttribute('aria-label', name + ' rotation ranges');
        Array.from(bar.children).forEach((segment, i) => {
            segment.style.width = values[i] + '%';
            segment.disabled = values[i] === 0;
            segment.classList.toggle('show-label', values[i] >= 30);
            segment.classList.toggle('highlight', i === active);
            segment.setAttribute('aria-pressed', i === range);
            segment.setAttribute('aria-label', ranges[i] + ', ' + values[i].toFixed(1) + '% of scan pairs');
        });
        const share = values[active].toFixed(1) + '%';
        card.querySelector('.benchmark-active-range').textContent = ranges[active];
        card.querySelector('.benchmark-value').textContent = share;
        return name + ' ' + share;
    });
    const output = explorer.querySelector('output');
    output.setAttribute('aria-live', announce ? 'polite' : 'off');
    output.textContent = ranges[active] + ', ' + summary.join(', ');
}

function advance() {
    // Start each dataset with its large-rotation pairs, then step down through the bins.
    if (range === 0) dataset = datasets[(datasets.indexOf(dataset) + 1) % datasets.length];
    range = (range + ranges.length - 1) % ranges.length;
    render(false);
}

datasetButtons.forEach(button => button.addEventListener('click', () => {
    previewRange = null;
    dataset = button.dataset.dataset;
    render();
}));
render(false);
document.querySelector('#benchmark-fallback').hidden = true;
explorer.hidden = false;
enableTeaserAutoplay(explorer.closest('figure'), advance);
