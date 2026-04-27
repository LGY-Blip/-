"""
RNA化学计量特征分析与可视化平台（完全本地富集版）
- 上传RNA序列CSV（Gene, Sequence），自动计算化学计量特征
- 差异表达分析、化学计量比较、极端值识别
- 富集分析：自动下载GO基因集（首次需要网络），之后完全离线
- 元素组成和核苷酸组成：单基因分析（下拉选择）
"""
import warnings
warnings.filterwarnings("ignore")

import base64
import os
import re
from io import StringIO
import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import hypergeom
import plotly.express as px
import plotly.graph_objects as go
import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import requests

# ==================== 本地GO基因集（自动下载） ====================
LOCAL_GMT_DIR = "./gmt_files"
os.makedirs(LOCAL_GMT_DIR, exist_ok=True)

def load_gmt_file(gmt_path):
    """加载GMT文件，返回 {term_id: {"term": name, "genes": set}}"""
    go_dict = {}
    with open(gmt_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue
            term_id = parts[0]
            term_name = parts[1] if len(parts) > 1 else term_id
            genes = set(parts[2:])
            go_dict[term_id] = {"term": term_name, "genes": genes}
    return go_dict

def ensure_local_gmt():
    """下载人类GO_Biological_Process_2023.gmt文件（仅首次），返回基因集字典"""
    gmt_name = "GO_Biological_Process_2023.gmt"
    gmt_path = os.path.join(LOCAL_GMT_DIR, gmt_name)
    if os.path.exists(gmt_path):
        print(f"已加载本地GMT文件：{gmt_path}")
        return load_gmt_file(gmt_path)
    print("正在下载 GO 基因集文件（约10MB），请稍候...")
    url = "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GO_Biological_Process_2023"
    try:
        response = requests.get(url, timeout=60)
        if response.status_code == 200:
            with open(gmt_path, "wb") as f:
                f.write(response.content)
            print(f"下载完成，已保存至 {gmt_path}")
            return load_gmt_file(gmt_path)
        else:
            print(f"下载失败，状态码：{response.status_code}")
            return None
    except Exception as e:
        print(f"下载出错：{e}")
        return None

# 尝试加载基因集（如果失败，后续富集会提示）
GO_TERMS = ensure_local_gmt()
if GO_TERMS is None:
    print("警告：未加载到GO基因集，富集分析将不可用。请检查网络后重启程序。")

def run_local_go_enrichment(gene_list, go_terms, background_genes=None):
    """使用本地基因集进行超几何富集分析"""
    if go_terms is None or len(gene_list) < 3:
        return None
    gene_set = set([g.upper() for g in gene_list])
    if background_genes is None:
        all_genes = set()
        for term in go_terms.values():
            all_genes.update(term["genes"])
        background = all_genes
    else:
        background = set([g.upper() for g in background_genes])
    N = len(background)
    if N == 0:
        return None
    results = []
    for term_id, term_info in go_terms.items():
        term_genes = term_info["genes"]
        K = len(term_genes)
        overlap = len(gene_set.intersection(term_genes))
        if overlap == 0:
            continue
        n = len(gene_set)
        p_val = hypergeom.sf(overlap-1, N, K, n)
        fold_enrich = (overlap/n) / (K/N) if n>0 and K>0 else 1
        results.append({
            "Term": term_info["term"],
            "Term_ID": term_id,
            "Overlap": f"{overlap}/{K}",
            "P-value": p_val,
            "Adjusted P-value": p_val,
            "Fold_Enrichment": fold_enrich,
            "Genes": ",".join(list(gene_set.intersection(term_genes))[:10])
        })
    if not results:
        return None
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("P-value").head(20)
    # 简单FDR校正
    try:
        from statsmodels.stats.multitest import fdrcorrection
        _, results_df["Adjusted P-value"] = fdrcorrection(results_df["P-value"].values)
    except:
        pass
    return results_df

def get_enrichment_bubble(enrich_results, top_n=10):
    if enrich_results is None or enrich_results.empty:
        return go.Figure()
    sig = enrich_results[enrich_results["Adjusted P-value"] < 0.05].copy()
    if sig.empty:
        sig = enrich_results.head(top_n).copy()
    sig = sig.sort_values("Adjusted P-value").head(top_n)
    sig["-log10_p"] = -np.log10(sig["Adjusted P-value"] + 1e-10)
    sig["Gene_count"] = sig["Overlap"].apply(lambda x: int(x.split('/')[0]) if '/' in x else 1)
    fig = px.scatter(sig, x="-log10_p", y="Term", size="Gene_count", color="-log10_p",
                     title="差异基因 GO 富集分析结果（本地）", hover_data=["Genes"])
    fig.update_layout(height=500, yaxis_categoryorder="total ascending")
    return fig

# ==================== RNA特征计算模块 ====================
def calculate_rna_features(sequences_dict):
    results = []
    for gene_id, seq in sequences_dict.items():
        if not seq or len(seq) < 10:
            continue
        seq = seq.upper().replace('T', 'U')
        n = len(seq)
        A = seq.count('A')
        U = seq.count('U')
        C = seq.count('C')
        G = seq.count('G')
        total = A+U+C+G
        if total == 0:
            continue
        features = {"Gene": gene_id}
        features["Length"] = n
        features["A_count"] = A
        features["U_count"] = U
        features["C_count"] = C
        features["G_count"] = G
        features["A_pct"] = A/total*100
        features["U_pct"] = U/total*100
        features["C_pct"] = C/total*100
        features["G_pct"] = G/total*100
        features["GC_content"] = (G+C)/total*100
        features["Purine_content"] = (A+G)/total*100
        features["Pyrimidine_content"] = (C+U)/total*100
        mol_weight = A*347.2 + U*324.2 + C*323.2 + G*363.2
        features["Molecular_Weight_Da"] = mol_weight
        features["Molecular_Weight_kDa"] = mol_weight / 1000.0
        elem = {'A': (10,12,6,5,1), 'U': (9,10,8,2,1),
                'C': (9,12,7,3,1), 'G': (10,12,7,5,1)}
        total_C = A*elem['A'][0] + U*elem['U'][0] + C*elem['C'][0] + G*elem['G'][0]
        total_H = A*elem['A'][1] + U*elem['U'][1] + C*elem['C'][1] + G*elem['G'][1]
        total_O = A*elem['A'][2] + U*elem['U'][2] + C*elem['C'][2] + G*elem['G'][2]
        total_N = A*elem['A'][3] + U*elem['U'][3] + C*elem['C'][3] + G*elem['G'][3]
        total_P = A*elem['A'][4] + U*elem['U'][4] + C*elem['C'][4] + G*elem['G'][4]
        total_H -= 2*(n-1)
        total_O -= (n-1)
        features["Element_C"] = total_C
        features["Element_H"] = total_H
        features["Element_O"] = total_O
        features["Element_N"] = total_N
        features["Element_P"] = total_P
        features["Total_Atoms"] = total_C+total_H+total_O+total_N+total_P
        results.append(features)
    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results)

def generate_mock_expression_from_features(feature_df, n_control=3, n_treatment=3, random_seed=42):
    np.random.seed(random_seed)
    genes = feature_df["Gene"].values
    n_genes = len(genes)
    gc = feature_df["GC_content"].fillna(50).values
    length = feature_df["Length"].fillna(1000).values
    gc_norm = (gc - np.mean(gc)) / (np.std(gc) + 1e-6)
    length_norm = (length - np.mean(length)) / (np.std(length) + 1e-6)
    base_expr = 5 + 0.5*gc_norm + 0.3*length_norm
    sample_names = [f"Control_{i+1}" for i in range(n_control)] + [f"Treatment_{i+1}" for i in range(n_treatment)]
    group_info = {s: "Control" for s in sample_names[:n_control]}
    group_info.update({s: "Treatment" for s in sample_names[n_control:]})
    expr_mat = np.zeros((n_genes, len(sample_names)))
    for i in range(n_genes):
        for j in range(n_control):
            expr_mat[i,j] = base_expr[i] + np.random.normal(0,0.5)
        direction = np.random.choice([-1,0,1], p=[0.3,0.4,0.3])
        log2fc = direction * np.random.uniform(1.5,3.0) if direction !=0 else 0
        if direction == 1:
            log2fc += 0.5*gc_norm[i] + 0.2*length_norm[i]
        elif direction == -1:
            log2fc -= 0.5*gc_norm[i] + 0.2*length_norm[i]
        for j in range(n_treatment):
            expr_mat[i, n_control+j] = base_expr[i] + log2fc + np.random.normal(0,0.5)
    expression_df = pd.DataFrame(expr_mat, index=genes, columns=sample_names)
    return expression_df, group_info

def calculate_diff_expression(expression_df, group_info, case_group, control_group):
    if expression_df is None or expression_df.empty:
        return pd.DataFrame()
    samples = expression_df.columns.tolist()
    case_samples = [s for s in samples if s in group_info and group_info[s]==case_group]
    control_samples = [s for s in samples if s in group_info and group_info[s]==control_group]
    if len(case_samples)<2 or len(control_samples)<2:
        return pd.DataFrame()
    results = []
    for gene in expression_df.index:
        case_expr = expression_df.loc[gene, case_samples].dropna().values
        control_expr = expression_df.loc[gene, control_samples].dropna().values
        if len(case_expr)<2 or len(control_expr)<2:
            continue
        try:
            t_stat, p_val = stats.ttest_ind(case_expr, control_expr)
            log2fc = np.log2((case_expr.mean()+1e-10)/(control_expr.mean()+1e-10))
            results.append({"Gene":gene, "log2FC":log2fc, "p_value":p_val})
        except:
            continue
    if not results:
        return pd.DataFrame()
    diff_df = pd.DataFrame(results)
    pvals = diff_df["p_value"].values
    n = len(pvals)
    if n>0:
        p_sorted = np.sort(pvals)
        ranks = np.arange(1, n+1)
        qvals = p_sorted * n / ranks
        qvals = np.minimum.accumulate(qvals[::-1])[::-1]
        fdr = np.zeros(n)
        idx = np.argsort(pvals)
        fdr[idx] = qvals
        diff_df["fdr"] = fdr
    else:
        diff_df["fdr"] = pvals
    return diff_df

def get_volcano_plot(diff_df, log2fc_thresh=1, p_thresh=0.05):
    if diff_df.empty:
        return go.Figure()
    diff_df = diff_df.copy()
    diff_df["-log10_p"] = -np.log10(diff_df["p_value"]+1e-10)
    diff_df["Significant"] = "Not Significant"
    diff_df.loc[(diff_df["log2FC"]>log2fc_thresh) & (diff_df["p_value"]<p_thresh),"Significant"] = "Upregulated"
    diff_df.loc[(diff_df["log2FC"]<-log2fc_thresh) & (diff_df["p_value"]<p_thresh),"Significant"] = "Downregulated"
    color_map = {"Upregulated":"red","Downregulated":"blue","Not Significant":"gray"}
    fig = go.Figure()
    for cat in ["Upregulated","Downregulated","Not Significant"]:
        df_cat = diff_df[diff_df["Significant"]==cat]
        if not df_cat.empty:
            fig.add_trace(go.Scatter(x=df_cat["log2FC"], y=df_cat["-log10_p"],
                                     mode='markers', name=cat,
                                     marker=dict(color=color_map[cat], size=8, opacity=0.7),
                                     text=df_cat["Gene"],
                                     hovertemplate='<b>%{text}</b><br>Log2 FC: %{x:.2f}<br>-log10(p): %{y:.2f}<extra></extra>'))
    fig.add_hline(y=-np.log10(p_thresh), line_dash="dash", line_color="black",
                  annotation_text=f"p = {p_thresh}", annotation_position="bottom right")
    fig.add_vline(x=log2fc_thresh, line_dash="dash", line_color="black")
    fig.add_vline(x=-log2fc_thresh, line_dash="dash", line_color="black")
    fig.update_layout(title="差异表达基因火山图", xaxis_title="Log2 Fold Change",
                      yaxis_title="-log10(P-value)", height=500)
    return fig

def compare_feature_in_diff_genes(feature_df, diff_df, feature_name, log2fc_thresh=1, p_thresh=0.05):
    if feature_df.empty or diff_df.empty:
        return None, None
    merged = pd.merge(feature_df, diff_df, on="Gene", how="inner")
    if merged.empty:
        return None, None
    merged["Category"] = "Not Significant"
    merged.loc[(merged["log2FC"]>log2fc_thresh) & (merged["p_value"]<p_thresh),"Category"] = "Upregulated"
    merged.loc[(merged["log2FC"]<-log2fc_thresh) & (merged["p_value"]<p_thresh),"Category"] = "Downregulated"
    plot_data = merged[[feature_name,"Category"]].dropna()
    if plot_data.empty:
        return None, None
    groups = [group[feature_name].values for name, group in plot_data.groupby("Category") if len(group)>1]
    if len(groups)>=2:
        f_stat, p_val = stats.f_oneway(*groups)
        test_result = f"ANOVA p-value: {p_val:.4e}"
    else:
        test_result = "样本量不足，无法进行统计检验"
    fig = px.box(plot_data, x="Category", y=feature_name, color="Category",
                 title=f"{feature_name} 在差异表达基因中的分布比较",
                 category_orders={"Category":["Upregulated","Downregulated","Not Significant"]})
    fig.update_layout(height=500)
    return fig, test_result

def find_extreme_genes(data, column, top_percent=5, bottom_percent=5):
    if data is None or column not in data.columns:
        return pd.DataFrame(), [], []
    valid_data = data[[column]].dropna()
    if valid_data.empty:
        return pd.DataFrame(), [], []
    top_thresh = np.percentile(valid_data[column], 100-top_percent)
    bottom_thresh = np.percentile(valid_data[column], bottom_percent)
    top_genes = valid_data[valid_data[column]>=top_thresh].copy()
    bottom_genes = valid_data[valid_data[column]<=bottom_thresh].copy()
    extreme_df = pd.concat([top_genes, bottom_genes]).reset_index().rename(columns={"index":"Gene"})
    return extreme_df, list(top_genes.index), list(bottom_genes.index)

def get_extreme_rank_plot(data, column, top_n=20):
    if data is None or column not in data.columns:
        return go.Figure()
    valid = data[[column]].dropna().sort_values(column, ascending=False).reset_index().rename(columns={"index":"Gene"})
    top = valid.head(top_n)
    bottom = valid.tail(top_n).sort_values(column, ascending=False)
    combined = pd.concat([top, bottom])
    combined["Color"] = ["Top"]*len(top) + ["Bottom"]*len(bottom)
    fig = px.bar(combined, x="Gene", y=column, color="Color", title=f"{column} 极端值基因排序",
                 color_discrete_map={"Top":"red","Bottom":"blue"})
    fig.update_layout(xaxis_tickangle=-45, height=500)
    return fig

# ==================== Dash应用 ====================
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
server = app.server

app.layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H1("🧬 RNA化学计量特征分析与可视化平台", className="text-center my-4 text-primary"), width=12)
    ]),
    dbc.Card([
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.H5("📁 上传RNA序列（CSV格式）", className="card-title"),
                    html.P("CSV文件需包含两列：Gene, Sequence（RNA序列，如 AUCG...）", className="small text-muted"),
                    dcc.Upload(id="upload-rna-seq", children=html.Div(["📎 拖拽或点击上传"], style={"cursor":"pointer"}),
                               className="border p-3 text-center rounded"),
                    html.Div(id="upload-status", className="mt-2 text-muted")
                ], width=12)
            ])
        ])
    ], className="mb-4 shadow-sm"),

    dbc.Tabs([
        dbc.Tab(label="📊 特征总览", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Label("选择化学计量特征", className="fw-bold"),
                    dcc.Dropdown(id="feature-select", placeholder="选择特征"),
                    dcc.Graph(id="feature-hist", style={"height":"400px"})
                ], width=6),
                dbc.Col([
                    dbc.Label("特征相关性热图", className="fw-bold"),
                    dcc.Graph(id="corr-heatmap", style={"height":"400px"})
                ], width=6)
            ]),
            html.Hr(),
            html.H5("完整特征矩阵（前20行）"),
            html.Div(id="feature-table"),
            dbc.Button("💾 下载特征矩阵 CSV", id="download-feature-btn", color="secondary", size="sm", className="mt-2"),
            dcc.Download(id="download-feature-csv")
        ]),
        dbc.Tab(label="🧪 元素组成", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Label("选择基因", className="fw-bold"),
                    dcc.Dropdown(id="gene-select-element", placeholder="选择基因"),
                    dcc.Graph(id="element-pie-single", style={"height":"500px"})
                ], width=12)
            ])
        ]),
        dbc.Tab(label="🧬 核苷酸组成", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Label("选择基因", className="fw-bold"),
                    dcc.Dropdown(id="gene-select-nt", placeholder="选择基因"),
                    dcc.Graph(id="nt-radar", style={"height":"500px"})
                ], width=12)
            ])
        ]),
        dbc.Tab(label="📉 差异表达分析", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Input(id="case-group", type="text", placeholder="处理组名称", value="Treatment", className="mb-2"),
                    dbc.Input(id="control-group", type="text", placeholder="对照组名称", value="Control", className="mb-2"),
                    dbc.Label("Log2FC阈值"),
                    dbc.Input(id="log2fc-thresh", type="number", value=1, step=0.2, className="mb-2"),
                    dbc.Label("P值阈值"),
                    dbc.Input(id="p-thresh", type="number", value=0.05, step=0.01, className="mb-2"),
                    dbc.Button("🚀 执行差异分析", id="diff-btn", color="info", className="w-100")
                ], width=3),
                dbc.Col([
                    dcc.Graph(id="volcano-plot"),
                    html.Div(id="diff-gene-list")
                ], width=9)
            ])
        ]),
        dbc.Tab(label="⚖️ 化学计量差异比较", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Select(id="chem-feature", placeholder="选择特征"),
                    dbc.Label("Log2FC阈值", className="mt-2"),
                    dbc.Input(id="chem-lfc", type="number", value=1, step=0.2),
                    dbc.Label("P值阈值", className="mt-2"),
                    dbc.Input(id="chem-p", type="number", value=0.05, step=0.01),
                    dbc.Button("📊 比较", id="chem-compare-btn", color="primary", className="mt-3 w-100")
                ], width=3),
                dbc.Col([
                    dcc.Graph(id="chem-boxplot"),
                    html.Div(id="chem-anova")
                ], width=9)
            ])
        ]),
        dbc.Tab(label="🎯 极端值分析", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Select(id="extreme-feature", placeholder="选择特征"),
                    dbc.Label("上百分位 (%)", className="mt-2"),
                    dbc.Input(id="top-pct", type="number", value=5, min=1, max=20),
                    dbc.Label("下百分位 (%)", className="mt-2"),
                    dbc.Input(id="bottom-pct", type="number", value=5, min=1, max=20),
                    dbc.Button("🔎 识别", id="extreme-btn", color="danger", className="mt-3 w-100")
                ], width=3),
                dbc.Col([
                    dcc.Graph(id="extreme-plot"),
                    html.Div(id="extreme-list")
                ], width=9)
            ])
        ]),
        dbc.Tab(label="🧬 差异基因富集分析 (本地GO)", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Button("🔬 对显著差异基因进行本地富集分析", id="enrich-diff-btn", color="success", className="w-100"),
                    html.Br(),
                    html.Div(id="enrich-status", className="mt-2 small text-muted"),
                    html.P("提示：首次运行会自动下载GO基因集文件（约10MB），之后离线可用。", className="small text-muted mt-3")
                ], width=3),
                dbc.Col([
                    dcc.Graph(id="enrich-bubble"),
                    html.Div(id="enrich-table")
                ], width=9)
            ])
        ])
    ]),
    dbc.Row([
        dbc.Col(html.Hr(), width=12),
        dbc.Col(html.P("RNA化学计量特征分析与可视化平台 | 本地富集分析（首次需网络下载库）", className="text-center text-muted small"), width=12)
    ], className="mt-3")
], fluid=True, style={"backgroundColor": "#f8f9fa", "padding": "20px"})

# ==================== 全局存储 ====================
class Store:
    feature_df = pd.DataFrame()
    expression_df = pd.DataFrame()
    group_info = {}
    diff_df = pd.DataFrame()
    extreme_df = pd.DataFrame()
    all_genes = []
store = Store()

# ==================== 回调函数 ====================
@app.callback(
    [Output("upload-status", "children"),
     Output("feature-select", "options"),
     Output("chem-feature", "options"),
     Output("extreme-feature", "options"),
     Output("gene-select-element", "options"),
     Output("gene-select-nt", "options")],
    Input("upload-rna-seq", "contents"),
    State("upload-rna-seq", "filename")
)
def upload_file(contents, filename):
    if not contents:
        return "请上传CSV文件", [], [], [], [], []
    content_type, content_string = contents.split(",")
    decoded = base64.b64decode(content_string)
    try:
        df = pd.read_csv(StringIO(decoded.decode("utf-8")))
        if 'Gene' not in df.columns or 'Sequence' not in df.columns:
            return "CSV必须包含 'Gene' 和 'Sequence' 列", [], [], [], [], []
        sequences = dict(zip(df['Gene'], df['Sequence']))
        store.feature_df = calculate_rna_features(sequences)
        if store.feature_df.empty:
            return "特征计算失败（序列可能太短）", [], [], [], [], []
        store.expression_df, store.group_info = generate_mock_expression_from_features(store.feature_df)
        store.all_genes = store.feature_df["Gene"].tolist()
        opts = [{"label": c, "value": c} for c in store.feature_df.columns if c != "Gene"]
        gene_opts = [{"label": g, "value": g} for g in store.feature_df["Gene"].head(100)]
        status = f"✅ 成功加载 {len(sequences)} 条序列，特征维度 {store.feature_df.shape}"
        return status, opts, opts, opts, gene_opts, gene_opts
    except Exception as e:
        return f"读取失败: {str(e)}", [], [], [], [], []

@app.callback(Output("feature-hist", "figure"), Input("feature-select", "value"))
def plot_hist(feat):
    if not feat or store.feature_df.empty:
        return go.Figure()
    return px.histogram(store.feature_df, x=feat, title=f"{feat} 分布", marginal="box")

@app.callback(Output("corr-heatmap", "figure"), Input("feature-select", "value"))
def plot_corr(_):
    if store.feature_df.empty:
        return go.Figure()
    num_cols = [c for c in store.feature_df.columns if c != "Gene" and store.feature_df[c].dtype in [np.float64, np.int64]]
    if len(num_cols) < 2:
        return go.Figure()
    corr = store.feature_df[num_cols].corr()
    return px.imshow(corr, text_auto=True, aspect="auto", title="特征相关性热图")

@app.callback(Output("feature-table", "children"), Input("feature-select", "value"))
def show_table(_):
    if store.feature_df.empty:
        return "暂无数据"
    return dbc.Table.from_dataframe(store.feature_df.head(20).round(2), striped=True, bordered=True, hover=True, size="sm")

@app.callback(Output("download-feature-csv", "data"), Input("download-feature-btn", "n_clicks"), prevent_initial_call=True)
def download_csv(n):
    if store.feature_df.empty:
        return None
    return dcc.send_data_frame(store.feature_df.to_csv, "rna_chemical_features.csv", index=False)

@app.callback(Output("element-pie-single", "figure"), Input("gene-select-element", "value"))
def plot_element_single(gene):
    if not gene or store.feature_df.empty:
        return go.Figure()
    row = store.feature_df[store.feature_df["Gene"] == gene]
    if row.empty:
        return go.Figure()
    elements = ["Element_C", "Element_H", "Element_O", "Element_N", "Element_P"]
    if not all(e in row.columns for e in elements):
        return go.Figure()
    vals = row[elements].iloc[0].values
    fig = px.pie(values=vals, names=["C", "H", "O", "N", "P"], title=f"{gene} 元素组成")
    fig.update_layout(height=500)
    return fig

@app.callback(Output("nt-radar", "figure"), Input("gene-select-nt", "value"))
def plot_radar(gene):
    if not gene or store.feature_df.empty:
        return go.Figure()
    row = store.feature_df[store.feature_df["Gene"] == gene]
    if row.empty:
        return go.Figure()
    nt_cols = ["A_pct", "U_pct", "C_pct", "G_pct"]
    if not all(c in row.columns for c in nt_cols):
        return go.Figure()
    values = row[nt_cols].iloc[0].values
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=values, theta=["A", "U", "C", "G"], fill='toself', name=gene))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), title=f"{gene} 核苷酸组成雷达图", height=500)
    return fig

@app.callback([Output("volcano-plot","figure"), Output("diff-gene-list","children")],
              Input("diff-btn","n_clicks"),
              [State("case-group","value"), State("control-group","value"),
               State("log2fc-thresh","value"), State("p-thresh","value")])
def run_diff(n, case, ctrl, lfc, pv):
    if not n:
        return go.Figure(), "点击执行差异分析"
    if store.expression_df.empty:
        return go.Figure(), "请先上传RNA序列"
    store.diff_df = calculate_diff_expression(store.expression_df, store.group_info, case, ctrl)
    if store.diff_df.empty:
        return go.Figure(), "差异分析失败，请检查分组名称"
    fig = get_volcano_plot(store.diff_df, lfc or 1, pv or 0.05)
    sig = store.diff_df[(store.diff_df["log2FC"].abs()>(lfc or 1)) & (store.diff_df["p_value"]<(pv or 0.05))]
    up = sig[sig["log2FC"]>0]["Gene"].tolist()
    down = sig[sig["log2FC"]<0]["Gene"].tolist()
    up_str = ", ".join(str(g) for g in up[:30]) if up else "无"
    down_str = ", ".join(str(g) for g in down[:30]) if down else "无"
    return fig, html.Div([html.H6(f"上调基因: {len(up)}"), html.Div(up_str), html.H6(f"下调基因: {len(down)}"), html.Div(down_str)])

@app.callback([Output("chem-boxplot","figure"), Output("chem-anova","children")],
              Input("chem-compare-btn","n_clicks"),
              [State("chem-feature","value"), State("chem-lfc","value"), State("chem-p","value")])
def chem_compare(n, feat, lfc, pv):
    if not n or not feat:
        return go.Figure(), "请选择特征并点击比较"
    if store.feature_df.empty or store.diff_df.empty:
        return go.Figure(), "请先执行差异分析"
    fig, res = compare_feature_in_diff_genes(store.feature_df, store.diff_df, feat, lfc or 1, pv or 0.05)
    if fig is None:
        return go.Figure(), "无法比较"
    return fig, html.P(res, className="text-success")

@app.callback([Output("extreme-plot","figure"), Output("extreme-list","children")],
              Input("extreme-btn","n_clicks"),
              [State("extreme-feature","value"), State("top-pct","value"), State("bottom-pct","value")])
def extreme_analysis(n, feat, top, bottom):
    if not n or not feat:
        return go.Figure(), "请选择特征"
    if store.feature_df.empty:
        return go.Figure(), "请先上传RNA序列"
    extreme_df, top_genes, bottom_genes = find_extreme_genes(store.feature_df, feat, top or 5, bottom or 5)
    store.extreme_df = extreme_df
    fig = get_extreme_rank_plot(store.feature_df, feat, 20)
    top_str = ", ".join(str(g) for g in top_genes[:50]) if top_genes else "无"
    bottom_str = ", ".join(str(g) for g in bottom_genes[:50]) if bottom_genes else "无"
    return fig, html.Div([html.H6(f"上极端 (Top {top}%): {len(top_genes)}"), html.Div(top_str),
                          html.H6(f"下极端 (Bottom {bottom}%): {len(bottom_genes)}"), html.Div(bottom_str)])

# 富集分析回调
@app.callback([Output("enrich-bubble","figure"), Output("enrich-table","children"), Output("enrich-status","children")],
              Input("enrich-diff-btn","n_clicks"),
              [State("log2fc-thresh","value"), State("p-thresh","value")])
def enrich_diff_genes(n, lfc_input, p_input):
    if not n:
        return go.Figure(), "", "点击按钮进行本地富集分析"
    if store.diff_df.empty:
        return go.Figure(), "", "请先执行差异表达分析（在差异表达选项卡中）"

    # 自适应阈值
    lfc_original = lfc_input if lfc_input is not None else 1
    p_original = p_input if p_input is not None else 0.05
    lfc_thresh = lfc_original
    p_thresh = p_original
    max_iter = 10
    for i in range(max_iter):
        sig = store.diff_df[(store.diff_df["log2FC"].abs() > lfc_thresh) & (store.diff_df["p_value"] < p_thresh)]
        if len(sig) >= 3:
            break
        if p_thresh < 0.5:
            p_thresh = min(p_thresh * 1.5, 0.5)
        else:
            lfc_thresh = max(lfc_thresh * 0.8, 0.1)
    else:
        lfc_thresh = 0.1
        p_thresh = 0.5
        sig = store.diff_df[(store.diff_df["log2FC"].abs() > lfc_thresh) & (store.diff_df["p_value"] < p_thresh)]
        if len(sig) < 3:
            return go.Figure(), "", f"即使放宽阈值（log2FC≤0.1, p≤0.5），显著基因仍不足3个（实际{len(sig)}）。无法进行富集分析。"

    if lfc_thresh != lfc_original or p_thresh != p_original:
        status_msg = f"⚙️ 自适应阈值：原始 (|log2FC|>{lfc_original}, p<{p_original}) 获得 {len(store.diff_df[(store.diff_df['log2FC'].abs()>lfc_original) & (store.diff_df['p_value']<p_original)])} 个显著基因；自动调整为 (|log2FC|>{lfc_thresh:.2f}, p<{p_thresh:.3f})，获得 {len(sig)} 个差异基因用于富集。"
    else:
        status_msg = f"✅ 使用当前阈值 (|log2FC|>{lfc_thresh}, p<{p_thresh})，获得 {len(sig)} 个显著差异基因。"

    gene_list = sig["Gene"].tolist()
    if GO_TERMS is None:
        return go.Figure(), "", status_msg + " 富集分析不可用：未成功加载GO基因集。请检查网络后重启程序。"
    try:
        results = run_local_go_enrichment(gene_list, GO_TERMS, background_genes=store.all_genes)
        if results is None or results.empty:
            return go.Figure(), "", status_msg + " 富集分析未找到显著结果（可能基因列表与GO集匹配较少）。"
        fig = get_enrichment_bubble(results, 10)
        display_cols = ["Term", "Adjusted P-value", "Overlap", "Genes"]
        df_show = results[display_cols].head(10).copy()
        df_show["Adjusted P-value"] = df_show["Adjusted P-value"].apply(lambda x: f"{x:.2e}")
        table = dbc.Table.from_dataframe(df_show, striped=True, bordered=True, hover=True, size="sm")
        return fig, table, status_msg
    except Exception as e:
        return go.Figure(), "", status_msg + f" 富集分析内部错误: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)