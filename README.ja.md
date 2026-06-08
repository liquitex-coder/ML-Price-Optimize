# AI動的プライシング・発注シミュレーター (ML-Price-Optimize)

> 過去の販売実績と外部要因（季節性・トレンド・天候・プロモ）から将来需要を予測し、
> **利益を最大化する「動的価格」と「最適発注量」** を算出するデモプロダクトです。
> 決裁者に対し、勘と経験に頼る発注・価格設定から ML によるデータ駆動型へ移行する
> **利益改善（ROI）を金額ベースで証明** します。

English version: [README.md](README.md)

---

## なぜ価値があるのか（Value Proposition）

| | Before（従来） | After（本デモ） |
|---|---|---|
| 価格 | 一律固定価格 | 需要弾力性に基づく**動的最適価格** |
| 発注 | 実績平均ベースの勘発注 | **数理最適化（PuLP）**による発注点・発注量 |
| 結果 | 欠品・過剰在庫・取りこぼし | 欠品リスクを許容範囲に抑えつつ利益最大化 |

ダッシュボードの「財務インパクト」ブロックで、Before と After の**総利益額の差分（改善額・改善率）**を
折れ線・棒グラフで提示します。

---

## クイックスタート

```bash
pip install -r requirements.txt
streamlit run app.py
```

`git clone` 直後でも `data/sales.csv`（合成データ）が同梱されているため、**外部接続なし**で
即座に起動できます（NFR-2）。

### データソースの切替（サンプル / 自社データ）
サイドバー先頭の「データソース」で、**同梱サンプル**と**自社CSVのアップロード**を切り替えられます。
アップロードを選ぶと、期待フォーマットの**テンプレCSVをダウンロード**でき、必須列（`date, sku,
product, price, units_sold, unit_cost, base_price, elasticity`）を検証して不足列を明示します。
価格・原価・弾力性はデータ自身から読むため、**任意のSKU**のデータでそのまま動きます（カタログ非依存）。

データを再生成する場合:

```bash
python scripts/generate_data.py --seed 42
```

テスト:

```bash
python -m pytest -q
```

---

## アーキテクチャ

```
                +------------------------+
   合成データ    |  data_gen.py (FR-2,20,22)
  sales.csv  -->|  trend+季節性+天候+promo |
                |  +価格弾力性            |
                +-----------+------------+
                            |
              +-------------v--------------+
              | forecasting.py (FR-1,3,4,22)|
              | LightGBM ラグ/カレンダー    |
              | 分位点回帰 (10/50/90%)      |
              | backtest: MAPE/RMSE (NFR-3) |
              +-------------+--------------+
                            |  予測(下限/中央/上限)
              +-------------v--------------+
              | optimization.py (FR-5,6,7) |
              | ・価格最適化(弾力性×利益)   |
              | ・発注最適化(PuLP 線形計画) |
              +-------------+--------------+
                            |
              +-------------v--------------+
              |     roi.py (FR-8)          |
              | Before vs After 利益比較    |
              +-------------+--------------+
                            |
              +-------------v--------------+
              |  app.py (FR-9,10)          |
              | Streamlit + Plotly 3ブロック |
              | スライダー: リードタイム/欠品率|
              +----------------------------+
```

ダッシュボードの 3 ブロック（FR-10）:
1. **需要予測チャート** — 信頼区間バンド付き（FR-3, FR-4）
2. **最適価格・発注提案** — 価格→利益曲線、発注点・安全在庫・LP status（FR-5, FR-6, FR-7）
3. **財務インパクト** — Before/After の累積利益（折れ線）と総利益（棒）（FR-8）

サイドバーの**リードタイム**・**許容欠品率**スライダーを動かすと即座に再計算されます（FR-9）。

---

## 合成データの仕組み（FR-2 / FR-20 / FR-22）

`src/price_optimize/data_gen.py` が、製品ごとに以下を掛け合わせた日次需要を生成します。

- 緩やかな**トレンド**（乗算）
- **週次・年次の季節性**（正弦波）
- **天候効果**（標準化気温に対する感度。アイスは高温で増、コーヒーは減）
- **プロモーションリフト**（フラグ on で需要増）
- **価格弾力性**: `demand ∝ (price / base_price) ^ elasticity`（FR-22）

乱数シード固定（既定 42）で**完全再現可能**（FR-20）。ノイズは Poisson で付与します。
出力列: `date, sku, product, price, promo, temperature, temp_z, weather, units_sold, inventory, unit_cost, base_price, elasticity`。

---

## 需要予測（FR-1 / FR-3 / FR-4 / NFR-3）

- **LightGBM** をデフォルトに採用（Prophet は本環境では未使用）。
- 特徴量: 価格・プロモ・気温・曜日・月・週・年内位置（sin/cos）・トレンド、
  および**ラグ特徴量**（1/7/14/28日）・移動平均（7/28日）。
- **分位点回帰**（α=0.1 / 0.5 / 0.9）で下限・中央・上限の信頼区間を同時推定（FR-4）。
- 予測期間は既定 **30 日**、製品別・日次（FR-3）。
- `backtest_metrics()` が直近をホールドアウトし **MAPE / RMSE** を提示（NFR-3）。

---

## 最適化（FR-5 / FR-6 / FR-7）

- **価格最適化（FR-5）**: 一定弾力性モデル `(p-cost)×demand(p)` を価格帯で最大化。
- **発注最適化（FR-6, FR-7）**: **PuLP の線形計画**として定式化。
  - 目的関数: 利益 = 粗利×販売 − 保管コスト×残在庫 − 廃棄コスト×残在庫
  - 制約: リードタイム需要 + 安全在庫（許容欠品率から `z·σ·√L`）をカバー
  - 解の `status` は **Optimal** を返す
- 許容欠品率を厳しくすると安全在庫・発注点が増え、リードタイムを伸ばすと発注点が上がります。

---

## エッジケース（FR-21）

需要ゼロ・在庫ゼロ・価格欠損などでもアプリ／パイプラインが**例外停止しない**ことを
`tests/test_edgecases.py` で検証しています。

---

## 要件トレーサビリティ

要件の機械可読アンカーは [`docs/requirements/`](docs/requirements/) を参照:
- [`A_requirements.md`](docs/requirements/A_requirements.md) — 要件定義（FR-1..FR-10, NFR-1..NFR-3）
- [`B_acceptance.md`](docs/requirements/B_acceptance.md) — 受け入れ条件（+ FR-20, FR-21, FR-22）

各テストファイル冒頭にトレーサビリティ対応表があり、すべてのアンカーに
`# covers: FR-x` / `# covers: NFR-x` マーカーを付与しています。

| 要件 | 実装 | テスト |
|---|---|---|
| FR-1 LightGBM 予測 | `forecasting.train` | `test_forecasting.py` |
| FR-2 入力データ | `data_gen.generate_sales` | `test_data_gen.py` |
| FR-3 30日予測 | `forecasting.forecast` | `test_forecasting.py` |
| FR-4 信頼区間 | 分位点回帰 | `test_forecasting.py` |
| FR-5 動的価格 | `optimization.optimize_price` | `test_optimization.py` |
| FR-6 最適発注点 | `optimization.optimize_order` | `test_optimization.py` |
| FR-7 PuLP 線形計画 | `optimization.optimize_order` | `test_optimization.py` |
| FR-8 ROI比較 | `roi.simulate_before_after` | `test_roi.py` |
| FR-9 スライダー再計算 | `app.py` / `roi` | `test_roi.py`, `test_edgecases.py` |
| FR-10 ダッシュボード3ブロック | `app.py` | `test_edgecases.py` |
| NFR-1/2/3 | Python3.11 / 同梱データ / backtest | 各テスト |
| FR-20/21/22 | シード固定 / 例外耐性 / 弾力性 | 各テスト |

---

## プロジェクト構成

```
ML-Price-Optimize/
  app.py                              # Streamlit ダッシュボード
  scripts/generate_data.py            # 合成データ生成 CLI
  data/sales.csv                      # 同梱サンプル
  src/price_optimize/
    config.py  data_gen.py  forecasting.py  optimization.py  roi.py
  tests/                              # pytest（全アンカーをカバー）
  docs/requirements/                 # A/B 要件文書
```

ライセンス: MIT
