import type GUI from 'lil-gui';

type PanelId = 'galaxy' | 'observation' | 'navigation' | 'analysis';

export function setupInspector(panels: Record<PanelId, GUI>): void {
  const search = document.querySelector<HTMLInputElement>('#viewer-search')!;
  const navigation = document.querySelector<HTMLElement>('#navigation-actions')!;
  const performance = document.querySelector<HTMLElement>('#performance-panel')!;
  const status = document.querySelector<HTMLElement>('#search-status')!;
  const scroll = document.querySelector<HTMLElement>('.panel-scroll')!;
  const buttons = Array.from(document.querySelectorAll<HTMLButtonElement>('[data-panel]'));
  const groups = Object.entries(panels) as [PanelId, GUI][];
  for (const [, folder] of groups) {
    folder.domElement.classList.add('inspector-section');
  }

  let active: PanelId = 'galaxy';
  const beforeSearch = new Map<GUI, boolean>();

  function filterFolder(folder: GUI, keywords: string[], ancestorLabel: string): number {
    const label = `${ancestorLabel} ${folder.$title.textContent ?? ''}`.toLowerCase();
    let matches = 0;
    for (const controller of folder.controllers) {
      const haystack = `${label} ${controller.$name.textContent ?? ''}`.toLowerCase();
      const match = keywords.every(word => haystack.includes(word));
      controller.domElement.hidden = !match;
      matches += Number(match);
    }
    for (const child of folder.folders) matches += filterFolder(child, keywords, label);
    if (keywords.length) {
      if (!beforeSearch.has(folder)) beforeSearch.set(folder, !folder._closed);
      if (matches) folder.open();
    } else if (beforeSearch.has(folder)) {
      folder.open(beforeSearch.get(folder));
      beforeSearch.delete(folder);
    }
    folder.domElement.hidden = matches === 0;
    return matches;
  }

  function update(): void {
    const keywords = search.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const searching = keywords.length > 0;
    const cameraMatches = searching && keywords.every(word => 'camera mode orbit fly navigate'.includes(word));
    let matches = Number(cameraMatches);
    for (const [id, folder] of groups) {
      const count = filterFolder(folder, keywords, '');
      folder.domElement.hidden = searching ? count === 0 : active !== id;
      matches += count;
    }
    for (const button of buttons) {
      const selected = !searching && button.dataset.panel === active;
      button.classList.toggle('active', selected);
      button.setAttribute('aria-pressed', String(selected));
    }
    navigation.hidden = searching ? !cameraMatches : active !== 'navigation';
    performance.hidden = searching || active !== 'analysis';
    status.hidden = !searching;
    status.textContent = matches ? `${matches} ${matches === 1 ? 'setting' : 'settings'} across all categories` : 'No settings match your search.';
  }

  search.addEventListener('input', () => {
    scroll.scrollTop = 0;
    update();
  });
  search.addEventListener('keydown', event => {
    if (event.key === 'Escape' && search.value) {
      search.value = '';
      update();
    }
  });
  for (const button of buttons) {
    button.addEventListener('click', () => {
      active = button.dataset.panel as PanelId;
      search.value = '';
      scroll.scrollTop = 0;
      update();
    });
  }
  update();
}
