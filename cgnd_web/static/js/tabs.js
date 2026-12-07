// Show one tab (div.tab[data-tab]) at a time: the one named in the URL hash, else the last one viewed.
// Figures in hidden tabs are lazy images, so they load only when their tab is first shown.
const tabs = document.querySelectorAll('div.tab');
const links = document.querySelectorAll('.tabs a');

function show(name) {
  if (!Array.from(tabs).some(t => t.dataset.tab === name)) name = tabs[0].dataset.tab;
  tabs.forEach(t => { t.hidden = t.dataset.tab !== name; });
  links.forEach(a => a.classList.toggle('active', a.dataset.tab === name));
  localStorage.setItem('tab', name);
}

// no element has the tab's name as id, so following a tab link changes the hash without scrolling
window.addEventListener('hashchange', () => show(location.hash.slice(1)));
show(location.hash.slice(1) || localStorage.getItem('tab'));
