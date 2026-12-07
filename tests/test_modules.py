import numpy as np
import pandas as pd
import pytest

from cgnd_web import build, plots


def test_module_profiles_average_gene_z_scores(tmp_path):
    spatial = pd.DataFrame({
        'gene': ['g1', 'g1', 'g1', 'g2', 'g2', 'g1'], 'tissue': 'Spinal_Cord',
        'region': ['Vent_Horn', 'Dors_Horn', 'Pia', 'Vent_Horn', 'Dors_Horn', 'Vent_Horn'],
        'diagnosis': ['Control'] * 5 + ['ALS'], 'value': [3., 1., 100., 5., 5., 50.]})
    path = tmp_path / 'modules.tsv'
    pd.DataFrame({'id': ['g1', 'g2'], 'Module_Class': 'C', 'Module': [0, 1]}).to_csv(path, sep='\t', index=False)
    genes, profiles = build.modules(path, spatial)
    assert genes.columns.tolist() == ['gene', 'cls', 'module']
    p = profiles.set_index(['module', 'region']).value
    # controls only; Pia skipped; z over 2 regions is +-1/sqrt(2); g2 is flat, so module 1 has no profile
    assert p[0, 'Vent_Horn'] == pytest.approx(2 ** -0.5) and p[0, 'Dors_Horn'] == pytest.approx(-2 ** -0.5)
    assert set(profiles.region) == {'Vent_Horn', 'Dors_Horn'} and set(profiles.module) == {0}


def test_jaccard_between_modules():
    modules = pd.DataFrame({'gene': ['a', 'b', 'c', 'a', 'b', 'c'], 'cls': ['X'] * 3 + ['Y'] * 3,
                            'module': [1, 1, 2, 1, 2, 2]})
    j = plots.jaccard(modules)
    assert j.loc[('X', 1), ('Y', 1)] == pytest.approx(1 / 2)  # {a, b} vs {a}
    assert j.loc[('X', 1), ('Y', 2)] == pytest.approx(1 / 3)  # {a, b} vs {b, c}
    assert j.loc[('X', 2), ('X', 1)] == 0 and (j.index == j.columns).all()


def test_pair_jaccard_puts_matches_on_the_diagonal():
    # X1 = Y2 exactly, X2 = {c, d} overlaps Y1 = {c} by half, Y3 shares nothing with X
    modules = pd.DataFrame({'gene': list('abcd') + list('abcf'), 'cls': ['X'] * 4 + ['Y'] * 4,
                            'module': [1, 1, 2, 2, 2, 2, 1, 3]})
    j = plots.pair_jaccard(modules, 'X', 'Y')
    assert j.loc[1, 2] == 1 and j.loc[2, 1] == 0.5 and j.loc[1, 1] == 0
    assert [(r, c) for r, c in zip(j.index, j.columns)] in ([(1, 2), (2, 1)], [(2, 1), (1, 2)])
    assert j.columns[-1] == 3


def test_enrichment_svg_handles_no_terms():
    terms = pd.DataFrame(columns=['term', 'name', 'p_value', 'term_size', 'intersection_size'])
    assert b'No significant terms' in plots.enrichment_svg(terms, 'title')


def test_enrichment_drops_generic_terms(tmp_path):
    from conftest import GENERIC, ONTOLOGY
    (tmp_path / 'filter.py').write_text(GENERIC)
    generic = build.generic_terms(tmp_path / 'filter.py')
    assert generic == {'GO:0008150'}
    ONTOLOGY.to_csv(tmp_path / 'ontology.tsv', sep='\t')
    assert build.enrichment(tmp_path / 'ontology.tsv', generic).term.tolist() == ['GO:1', 'GO:2', 'GO:3', 'REAC:1', 'TF:1']
    (tmp_path / 'filter.py').write_text('OTHER = []')
    with pytest.raises(ValueError):
        build.generic_terms(tmp_path / 'filter.py')


def test_module_stats_welch_and_bh():
    from scipy import stats
    ctrl, als = [0.2, 0.3, 0.4, 0.35], [0.5, 0.7, 0.6]
    rows = [('Control', v) for v in ctrl] + [('ALS', v) for v in als] + [('ALSci', 0.9), ('ALSci', 0.8)]
    u = pd.DataFrame(rows, columns=['diagnosis', 'score']).assign(cls='C', module=1, tissue='T', unit='u')
    v = u.assign(unit='v', score=u.score + [0, 0, 0, 0, 0.3, -0.2, 0, 0, 0])  # a second test, for BH
    d = build.module_stats(pd.concat([u, v])).set_index(['unit', 'diagnosis'])
    assert d.p['u', 'ALS'] == pytest.approx(stats.ttest_ind(als, ctrl, equal_var=False).pvalue)
    assert d.l2fc['u', 'ALS'] == pytest.approx(np.log2(0.6 / 0.3125))
    assert np.isnan(d.p['u', 'ALSci']) and d.l2fc['u', 'ALSci'] == pytest.approx(np.log2(0.85 / 0.3125))  # 2 < MIN_N
    assert np.isnan(d.p['u', 'Control']) and np.isnan(d.l2fc['u', 'Control']) and d.n['u', 'Control'] == 4
    tested = d.p.dropna()
    assert len(tested) == 2 and d.padj.dropna().tolist() == pytest.approx(stats.false_discovery_control(tested).tolist())


def test_module_score_figures():
    stats = pd.DataFrame({'tissue': 'Spinal_Cord', 'unit': ['Vent_Horn', 'Vent_Horn'], 'diagnosis': ['Control', 'ALS'],
                          'n': [4, 3], 'mean': [0.3, 0.6], 'l2fc': [np.nan, 1.0], 'p': [np.nan, 0.001],
                          'padj': [np.nan, 0.01]})
    assert b'N=3' in plots.module_spatial_scores_svg(stats, 'title')
    assert b'<svg' in plots.module_sn_svg(stats.assign(unit='Astrocyte'), 'title')
    assert b'<svg' in plots.module_sn_svg(stats.iloc[:0], 'title')  # module with no scores
