"""Match database annotations to explicit ontology branches and compare them with the human screen."""

import hashlib
import re
import networkx as nx
import obonet
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import mstats
from greek_letters import spell_greek_letters
from analysis_paths import input_data_folder, prepared_data_folder, main_screen_output_folder, require_file

PAIR_KEYS = ['cell_type', 'cytokine']
IG_EFFECTS = ['Activate', 'Differentiate', 'Inhibit', 'Kill', 'Polarize', 'Recruit', 'Survive']


def canonical_cytokine(name):
    """Normalize the analysis names assigned by notebook 0."""
    name = spell_greek_letters(name)
    aliases = {'IL-1alpha': 'IL-1-alpha', 'IL-1beta': 'IL-1-beta', 'IL-36alpha': 'IL-36-alpha', 'FGF2': 'FGF-beta', 'LT-alpha1/beta2': 'LT-alpha1-beta2', 'LT-alpha2/beta1': 'LT-alpha2-beta1'}
    return aliases.get(name, name)


def normalize_clid(values):
    """Accept CL identifiers, underscore identifiers, and ontology URLs."""
    return values.astype('string').str.extract(r'(CL[:_]\d+)', expand=False).str.replace('_', ':', regex=False)


def load_cell_ontology():
    """Read only is_a relationships, oriented from parent to child."""
    path = require_file(input_data_folder / 'cell_ontology/cl-basic.obo', 'local Cell Ontology')
    ontology = obonet.read_obo(path)
    graph = nx.DiGraph()
    graph.add_nodes_from(ontology.nodes(data=True))
    graph.add_edges_from((parent, child) for child, parent, relation in ontology.edges(keys=True) if relation == 'is_a')
    return graph


def expand_cell_type_roots(graph, cell_type_roots, excluded_roots, exact_matches):
    """Expand each root through is_a descendants; apply explicit exclusions and exact overrides.

    Exact overrides replace the ordinary subtree result for those identifiers.
    Reaching a term by multiple ontology paths never duplicates a match.
    """
    terms = {term for roots in cell_type_roots.values() for term in roots} | {term for roots in excluded_roots.values() for term in roots} | set(exact_matches)
    unknown = terms - set(graph)
    if unknown:
        raise ValueError(f'Unknown Cell Ontology terms: {sorted(unknown)}')
    unknown_groups = {group for groups in exact_matches.values() for group in groups} - set(cell_type_roots)
    if unknown_groups:
        raise ValueError(f'Exact overrides use undefined cell types: {sorted(unknown_groups)}')
    records = []
    for cell_type, roots in cell_type_roots.items():
        excluded = set().union(*[nx.descendants(graph, root) | {root} for root in excluded_roots.get(cell_type, [])])
        matched_roots = {}
        for root in roots:
            for term in (nx.descendants(graph, root) | {root}) - excluded - set(exact_matches):
                matched_roots.setdefault(term, []).append(root)
        for term in sorted(matched_roots):
            records.append({'CLID': term, 'CL_name': graph.nodes[term]['name'], 'cell_type': cell_type, 'match_rule': 'subtree', 'matched_roots': ';'.join(matched_roots[term])})
    for term, cell_types in exact_matches.items():
        for cell_type in dict.fromkeys(cell_types):
            records.append({'CLID': term, 'CL_name': graph.nodes[term]['name'], 'cell_type': cell_type, 'match_rule': 'exact_shared_t', 'matched_roots': term})
    return pd.DataFrame(records, columns=['CLID', 'CL_name', 'cell_type', 'match_rule', 'matched_roots']).drop_duplicates(['CLID', 'cell_type'])


def load_database_cells(immunoglobe_clid_overrides):
    """List database cell labels and their identifiers, including generic T cells."""
    nodes = pd.read_excel(input_data_folder / 'immunoglobe/node_attributes.xlsx')
    ig = nodes.loc[nodes['Node_Type'] == 'Cell', ['NodeName_Original', 'Node_CrossRef']].rename(columns={'NodeName_Original': 'database_cell'})
    ig['database_cell'] = ig['database_cell'].str.strip()
    ig['CLID'] = normalize_clid(ig['Node_CrossRef'])
    ig['clid_source'] = 'database'
    fallback = ig['CLID'].isna() & ig['database_cell'].isin(immunoglobe_clid_overrides)
    ig.loc[fallback, 'CLID'] = ig.loc[fallback, 'database_cell'].map(immunoglobe_clid_overrides)
    ig.loc[fallback, 'clid_source'] = 'explicit_fallback'
    ig['database'] = 'ImmunoGlobe'
    raw = pd.read_csv(input_data_folder / 'immuneXpresso/ImmuneXpressoResults_Interactions.csv')
    imex = raw[['Cell Ontology ID', ' Cell Ontology Label']].drop_duplicates().rename(columns={' Cell Ontology Label': 'database_cell'})
    imex['database_cell'] = imex['database_cell'].str.strip()
    imex['CLID'] = normalize_clid(imex['Cell Ontology ID'])
    imex['database'] = 'ImmuneXpresso'
    imex['clid_source'] = 'database'
    columns = ['database', 'database_cell', 'CLID', 'clid_source']
    return pd.concat([ig[columns], imex[columns]], ignore_index=True).drop_duplicates()


def match_database_cells(database_cells, ontology_matches):
    """Expand each database label once per matching analysis cell type."""
    matches = database_cells.merge(ontology_matches, on='CLID', how='left', validate='many_to_many')
    matches['match_status'] = np.where(matches['cell_type'].notna(), 'matched', np.where(matches['CLID'].isna(), 'missing_CLID', 'outside_selected_branches'))
    return matches


def load_database_annotations():
    """Read downloaded annotations and the cytokine tables prepared by notebook 0."""
    path = require_file(prepared_data_folder / 'immunoglobe_cytokine_names.csv', 'ImmunoGlobe cytokine names prepared by notebook 0')
    cytokines = pd.read_csv(path)[['NodeName_Original', 'class_names']].drop_duplicates()
    cytokines['NodeName_Original'] = cytokines['NodeName_Original'].str.strip()
    if cytokines['NodeName_Original'].duplicated().any():
        raise ValueError('ImmunoGlobe cytokine names must map to unique harmonized names.')
    cytokine_names = cytokines.set_index('NodeName_Original')['class_names']
    cells = pd.read_excel(input_data_folder / 'immunoglobe/node_attributes.xlsx')
    cell_names = set(cells.loc[cells['Node_Type'] == 'Cell', 'NodeName_Original'].str.strip())
    raw = pd.read_excel(input_data_folder / 'immunoglobe/complete_immune_interaction_table.xlsx').drop_duplicates()
    raw['annotation_id'] = 'ig_' + raw.index.astype(str)
    raw['Source_Name'] = raw['Source_Name'].str.strip()
    raw['Target_Name'] = raw['Target_Name'].str.strip()
    frames = []
    for relation, cell_column, cytokine_column in [('target', 'Target_Name', 'Source_Name'), ('source', 'Source_Name', 'Target_Name')]:
        selected = raw[cell_column].isin(cell_names) & raw[cytokine_column].isin(cytokine_names.index)
        if relation == 'source':
            selected &= raw['Edge_Effect'].eq('Secrete')
        frame = raw.loc[selected, ['annotation_id', cell_column, cytokine_column, 'Edge_Effect']].rename(columns={cell_column: 'database_cell', cytokine_column: 'original_cytokine', 'Edge_Effect': 'effect'})
        frame['cytokine'] = frame['original_cytokine'].map(cytokine_names).map(canonical_cytokine)
        frame['relation'] = relation
        frame['database'] = 'ImmunoGlobe'
        frame['paper_count'] = np.nan
        frame['source_CLID'] = pd.NA
        frames.append(frame)
    path = require_file(prepared_data_folder / 'immunexpresso_interactions.csv', 'ImmuneXpresso interactions prepared by notebook 0')
    imex = pd.read_csv(path).drop_duplicates()
    imex['annotation_id'] = 'imex_' + imex.index.astype(str)
    imex['database'] = 'ImmuneXpresso'
    imex['database_cell'] = imex[' Cell Ontology Label'].str.strip()
    imex['source_CLID'] = normalize_clid(imex['Cell Ontology ID'])
    imex['original_cytokine'] = imex[' Cytokine Ontology Label']
    imex['cytokine'] = imex['class_names'].map(canonical_cytokine)
    imex['effect'] = imex[' Action Sentiment'].str.strip()
    actor = imex[' Actor'].str.strip()
    if not actor.isin(['cell', 'cytokine']).all():
        raise ValueError('Unexpected ImmuneXpresso actor labels.')
    imex['relation'] = np.where(actor.eq('cell'), 'source', 'target')
    imex['paper_count'] = pd.to_numeric(imex[' NumPapers'], errors='raise')
    frames.append(imex)
    columns = ['database', 'annotation_id', 'relation', 'database_cell', 'original_cytokine', 'cytokine', 'effect', 'paper_count', 'source_CLID']
    return pd.concat([frame[columns].astype({'paper_count': 'Float64', 'source_CLID': 'string'}) for frame in frames], ignore_index=True)


def map_database_annotations(annotations, database_matches):
    """Copy shared T-cell evidence in full to CD4 and CD8, once per annotation and group."""
    columns = ['database', 'database_cell', 'CLID', 'CL_name', 'cell_type', 'match_rule', 'matched_roots']
    mapping = database_matches.loc[database_matches['cell_type'].notna(), columns].drop_duplicates()
    matched = annotations.merge(mapping, on=['database', 'database_cell'], how='inner', validate='many_to_many')
    matched = matched[matched['source_CLID'].isna() | matched['source_CLID'].eq(matched['CLID'])]
    return matched.drop_duplicates(['database', 'annotation_id', 'cell_type'])


def build_reference_tables(annotations):
    """Aggregate evidence within each database before merging unique cell–cytokine pairs."""
    targets = annotations[annotations['relation'].eq('target')]
    ig = targets[targets['database'].eq('ImmunoGlobe')].groupby(PAIR_KEYS + ['effect']).size().unstack(fill_value=0).reindex(columns=IG_EFFECTS, fill_value=0)
    imex = targets[targets['database'].eq('ImmuneXpresso')].pivot_table(index=PAIR_KEYS, columns='effect', values='paper_count', aggfunc='sum', fill_value=0)
    imex = imex.reindex(columns=['Negative', 'Positive', 'Unknown'], fill_value=0).rename(columns=lambda value: 'papers_' + value.lower())
    effects = ig.add_prefix('ig_').join(imex, how='outer').fillna(0).reset_index()
    effects['has_ig'] = effects[['ig_' + effect for effect in IG_EFFECTS]].sum(axis=1) > 0
    effects['sum_papers'] = effects[['papers_negative', 'papers_positive', 'papers_unknown']].sum(axis=1)
    sources = annotations[annotations['relation'].eq('source')]
    source_ig = sources[sources['database'].eq('ImmunoGlobe')].groupby(PAIR_KEYS).size().rename('ig_source_annotations')
    source_imex = sources[sources['database'].eq('ImmuneXpresso')].groupby(PAIR_KEYS)['paper_count'].sum().rename('sum_papers')
    secretions = source_ig.to_frame().join(source_imex, how='outer').reset_index()
    secretions['has_ig'] = secretions['ig_source_annotations'].fillna(0) > 0
    for table, source in [(effects, targets), (secretions, sources)]:
        table['has_imexpresso'] = table['sum_papers'].fillna(0) > 0
        table['has_both'] = table['has_ig'] & table['has_imexpresso']
        shared_t = source.assign(shared_t=source['match_rule'].eq('exact_shared_t')).groupby(PAIR_KEYS)['shared_t'].any()
        table['includes_shared_t_annotation'] = pd.MultiIndex.from_frame(table[PAIR_KEYS]).map(shared_t).fillna(False).astype(bool)
    return effects, secretions


def normalize_paper_counts(values):
    """Winsorize observed counts at the upper 5%, then min–max scale to 0–100."""
    values = pd.to_numeric(values, errors='raise').replace([np.inf, -np.inf], np.nan)
    observed = values.dropna()
    result = pd.Series(np.nan, index=values.index, dtype=float)
    if observed.empty:
        return result
    clipped = pd.Series(np.asarray(mstats.winsorize(observed.to_numpy(), limits=[None, 0.05])), index=observed.index)
    spread = clipped.max() - clipped.min()
    result.loc[observed.index] = 100 * (clipped - clipped.min()) / spread if spread > 0 else 0.0
    return result


def relative_by_cytokine(matrix):
    """Divide each cytokine's measurements by its maximum across cell types."""
    maxima = matrix.max(axis=1)
    scaled = matrix.div(maxima.replace(0, np.nan), axis=0)
    scaled.loc[maxima == 0] = matrix.loc[maxima == 0]
    return scaled


def read_screen_matrix(filename, screen_cell_types, magnitude=False):
    """Load upstream results with the explicitly selected representative screen columns."""
    path = require_file(main_screen_output_folder / filename, 'notebook 1 output')
    matrix = pd.read_csv(path, index_col=0)
    matrix.index = matrix.index.map(canonical_cytokine)
    if matrix.index.has_duplicates:
        raise ValueError(f'Duplicate cytokine names after harmonization in {path}')
    matrix = matrix.rename(columns={screen: cell_type for cell_type, screen in screen_cell_types.items()})
    if matrix.columns.has_duplicates:
        raise ValueError(f'Duplicate screen cell types after harmonization in {path}')
    matrix = matrix.reindex(columns=[cell_type for cell_type in screen_cell_types if cell_type in matrix.columns])
    if magnitude:
        if matrix.min().min() < 0 or matrix.max().max() > 1:
            raise ValueError(f'Expected magnitudes between 0 and 1 in {path}')
        matrix = matrix * 100
    return matrix


def matrix_to_long(matrix, value_name):
    return matrix.rename_axis(index='cytokine', columns='cell_type').reset_index().melt(id_vars='cytokine', var_name='cell_type', value_name=value_name)


def correlation_record(frame, x, y, dataset, subset, cell_type='all'):
    """Report Spearman's rho, its unadjusted p-value, and complete-pair count."""
    pairs = frame[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    rho, pvalue = np.nan, np.nan
    if len(pairs) >= 3 and pairs[x].nunique() > 1 and pairs[y].nunique() > 1:
        rho, pvalue = stats.spearmanr(pairs[x], pairs[y])
    return {'dataset': dataset, 'subset': subset, 'cell_type': cell_type, 'rho': rho, 'pvalue': pvalue, 'n': len(pairs), 'cytokine': None}


def response_comparison(effects, magnitudes, coverage_cutoff=0.25):
    """Compare all available human responses with database support, without a cross-species intersection."""
    reference = effects[effects['cytokine'].isin(magnitudes.index)].copy()
    coverage = reference.groupby('cell_type')['has_imexpresso'].sum().reindex(magnitudes.columns, fill_value=0).rename('annotated_cytokines').to_frame()
    coverage['tested_cytokines'] = len(magnitudes)
    coverage['coverage'] = coverage['annotated_cytokines'] / coverage['tested_cytokines']
    coverage['high_coverage'] = coverage['coverage'] > coverage_cutoff
    reference['scaled_papers'] = reference.groupby('cell_type')['sum_papers'].transform(lambda values: normalize_paper_counts(values.where(values > 0)))
    comparison = matrix_to_long(magnitudes, 'response_magnitude').merge(reference, on=PAIR_KEYS, how='left', validate='one_to_one')
    comparison = comparison.merge(coverage.reset_index(names='cell_type'), on='cell_type', how='left', validate='many_to_one')
    for column in ['has_ig', 'has_imexpresso', 'has_both', 'includes_shared_t_annotation']:
        comparison[column] = comparison[column].astype('boolean').fillna(False).astype(bool)
    comparison['high_quality'] = comparison['has_both'] & comparison['high_coverage']
    records = []
    for subset, mask in {'annotated': comparison['has_imexpresso'], 'shared': comparison['has_both'], 'high_quality': comparison['high_quality']}.items():
        selected = comparison[mask]
        records.append(correlation_record(selected, 'response_magnitude', 'scaled_papers', 'human', subset))
        for cell_type, frame in selected.groupby('cell_type'):
            records.append(correlation_record(frame, 'response_magnitude', 'scaled_papers', 'human', subset, cell_type))
    return comparison, coverage, pd.DataFrame(records)


def read_secretion_matrix(filename, screen_cell_types):
    """Load a cell_type-by-cytokine export and normalize within the selected screen cell types."""
    path = require_file(main_screen_output_folder / filename, 'notebook 1 secretion expression export')
    frame = pd.read_csv(path).set_index('cell_type')
    if frame.index.has_duplicates or frame.columns.has_duplicates:
        raise ValueError(f'Duplicate cell types or cytokines in {path}')
    frame.columns = frame.columns.map(canonical_cytokine)
    frame = frame.rename(index={screen: cell_type for cell_type, screen in screen_cell_types.items()})
    if frame.index.has_duplicates or frame.columns.has_duplicates:
        raise ValueError(f'Duplicate names after harmonization in {path}')
    columns = [cell_type for cell_type in screen_cell_types if cell_type in frame.index]
    return relative_by_cytokine(frame.loc[columns].T)


def write_input_provenance(paths, destination):
    """Record the exact input files used to construct an output."""
    records = [{'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()} for path in paths]
    pd.DataFrame(records).to_csv(destination, index=False)


def summarize_cell_type_merging(annotations, cell_order):
    """Count unique cytokine relationships per CL term and after merging terms.

    A cytokine counts once per term or final group and role across both databases.
    Paper counts, effect categories, and repeated source rows do not inflate counts.
    """
    keys = ['cell_type', 'CLID', 'CL_name']
    unique = annotations.drop_duplicates(keys + ['relation', 'cytokine'])
    detailed = unique.groupby(keys + ['relation']).size().unstack('relation', fill_value=0).reindex(columns=['target', 'source'], fill_value=0).reset_index()
    shared_terms = annotations.loc[annotations['match_rule'].eq('exact_shared_t'), ['cell_type', 'CLID']].drop_duplicates()
    detailed = detailed.merge(shared_terms.assign(shared_t=True), on=['cell_type', 'CLID'], how='left', validate='one_to_one')
    detailed['shared_t'] = detailed['shared_t'].astype('boolean').fillna(False).astype(bool)
    detailed['total'] = detailed['target'] + detailed['source']
    group_positions = {cell_type: i for i, cell_type in enumerate(cell_order)}
    detailed = detailed.assign(group_order=detailed['cell_type'].map(group_positions)).sort_values(['group_order', 'total', 'CL_name'], ascending=[True, False, True]).drop(columns=['group_order', 'total']).reset_index(drop=True)
    grouped = unique.drop_duplicates(['cell_type', 'relation', 'cytokine']).groupby(['cell_type', 'relation']).size().unstack('relation', fill_value=0).reindex(index=cell_order, columns=['target', 'source'], fill_value=0)
    grouped['matched_CL_terms'] = detailed.groupby('cell_type')['CLID'].nunique().reindex(cell_order, fill_value=0)
    grouped['unmerged_target_sum'] = detailed.groupby('cell_type')['target'].sum().reindex(cell_order, fill_value=0)
    grouped['unmerged_source_sum'] = detailed.groupby('cell_type')['source'].sum().reindex(cell_order, fill_value=0)
    return detailed, grouped
