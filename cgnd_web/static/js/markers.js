// Choosing a preset gene list plots it at once; typing genes switches the list select to Custom, whose genes the
// server reads from the text box (without this script: choose Custom, then Plot).
const list = document.getElementById('gene-list');
const genes = document.getElementById('genes');

list.addEventListener('change', () => {
  if (list.value) {
    genes.value = list.selectedOptions[0].dataset.genes;
    list.form.submit();
  }
});
genes.addEventListener('input', () => { list.value = ''; });
