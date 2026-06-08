# 監査レポート — Claim Auditor 適用結果（AI動的プライシング・発注シミュレーター）

> 生成手段: `claim-audit place`（要件ギャップ）＋ `source_coverage.measure`（実装被覆）。
> いずれも LLM-free・決定論。要件アンカーは [`A_requirements.md`](A_requirements.md) / [`B_acceptance.md`](B_acceptance.md)。

## 1. 要件ギャップ（A=要件定義 ↔ B=受け入れ条件 の双方向 meet）

```
claim-audit place --spec docs/requirements/A_requirements.md \
                  --outcome docs/requirements/B_acceptance.md
```

| 領域 | アンカー | 意味 |
|---|---|---|
| **gap（抜け）** | `FR-20, FR-21, FR-22` | 受け入れ条件(B)が要求するが、元の要件定義書(A)に明示が無い項目 |
| **core（一致）** | `FR-1…FR-10, NFR-1…NFR-3`（13件） | A と B の両端で挟まれ確定した出荷コア |
| **over（A過剰）** | なし | A に在るが B が gate しない項目 |

### 検出された抜け（gap）への対応
元の要件定義書には記載が無かったが、デモとして出荷するには必要な 3 項目を機械検出した。
**いずれも本実装で手当て済み**（だが「要件段階では抜けていた」ことを記録する）:

- **FR-20** 合成データの再現性（シード固定）と生成スクリプト同梱 → `scripts/generate_data.py`
- **FR-21** 需要ゼロ・在庫ゼロ・価格欠損などのエッジケースで例外停止しない → `tests/test_edgecases.py`
- **FR-22** 価格→需要の弾力性係数を明示モデル化し価格変更を予測へ反映 → `data_gen` / `forecasting` / `optimization`

## 2. 実装被覆（要件アンカーがテストで witness されているか）

`source_coverage.measure`（`# covers: FR-x` マーカーの厳格 witness）:

| 指標 | 値 |
|---|---|
| 宣言アンカー（A） | 13 |
| 被覆（strict） | 13（**100.0%**） |
| 未被覆（実装の抜け） | なし |

加えて gap 項目 `FR-20 / FR-21 / FR-22` もテストに `# covers:` マーカーを持つ。

## 3. 結論
- 要件レベルの抜けは `FR-20/21/22` のみで、すべて実装・テスト済み。
- A の全要件はテストで決定論的に traceable（strict 100%）。
- **未対応の抜けは無し**。
