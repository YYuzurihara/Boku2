# Boku2

英語のドキュメントコメントと Rust の関数シグネチャから実装を生成する、小規模なコーディングモデルです。訓練用の仕様・参照解答・テストはすべて手続き的に生成し、モデルの重みと Byte-level BPE はゼロから学習します。教師あり学習（SFT）の後は、隔離した `rustc` と自動テストの結果を報酬にして強化学習（RLVR）を行います。[課題の解説](https://shuichi.github.io/boku/boku2.html)・[実装仕様書](https://github.com/shuichi/boku/blob/main/boku2-prompt.md)

| 構成 | パラメータ数 | 語彙数 | コンテキスト | 提供内容 |
| --- | ---: | ---: | ---: | --- |
| Boku2-120M | 116,412,672 | 16,384 | 2,048 | モデル設定・学習手順 |
| Boku2-350M | 354,480,640 | 16,384 | 4,096 | モデル設定・学習手順 |
| Boku2-mini | 918,912 | 1,024 | 1,024 | SFT と RLVR を実行した重み、HF・GGUF、評価記録 |

## 学習済みモデルを試す

`models/mini-rlvr/hf` は標準の Hugging Face Qwen3 チェックポイントです。同じ重みから作った BF16・Q8_0・Q4_K_M の GGUF も同梱しています。以下はリポジトリ直下から、付属の未学習問題を Q8_0 で解く例です。

```bash
third_party/llama.cpp/build/bin/llama-cli \
  -m models/mini-rlvr/boku2-Q8_0.gguf --binary-file examples/saturating.chatml \
  --no-conversation --no-display-prompt --temp 0 --repeat-penalty 1 -n 128
```

この問題で生成された関数は、整数の境界値を含む隠しテスト 13 件すべてに通りました。

```rust
pub fn derive_ukvljt(key: i64, values: i64) -> i64 {
    values.saturating_mul(9).saturating_add(key)
}
```

## セットアップ

Linux または WSL2 で実行します。以下は Ubuntu での例です。学習には CUDA または CPU を使用でき、検証器にはユーザー名前空間を利用できる Linux カーネルが必要です。

```bash
git clone --recurse-submodules https://github.com/YYuzurihara/Boku2.git
cd Boku2
sudo apt-get install rustc gcc g++ bubblewrap util-linux cmake ninja-build python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,gguf,plots]'
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -G Ninja \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build third_party/llama.cpp/build --target llama-cli llama-server llama-quantize -j4
python -m pytest -q
```

llama.cpp は `b6500` のコミット `a7a98e0` に固定しています。ビルド済みの別ディレクトリを使う場合は `BOKU2_LLAMA_DIR` にソース、`BOKU2_LLAMA_BUILD` にビルドディレクトリを指定できます。

## 学習と評価

120M 構成を合成データ約 24 億トークンでゼロから学習するには、GPU 環境で次を実行します。

```bash
bash scripts/train_120m.sh runs/120m-2p4b
```

この設定は問題を逐次生成し、学習中の関数名の重複と評価用の関数名を除きます。目標はパディングを除いた ChatML の問題文と解答の合計です。最後の例を最後まで使用するため、端数は 1 例分未満です。`sft/metrics.jsonl` に累積データトークン数と、実際に損失をかけた解答トークン数を記録します。中断した場合は同じコマンドで `sft/last.pt` から再開できます。学習完了後は `hf/` に重みを書き出します。

```bash
# 同梱の小規模実験を再現
bash scripts/reproduce_mini.sh runs/mini-reproduction

# 課題の標準構成で新規学習
bash scripts/run_pipeline.sh runs/baseline-120m
MODEL_CONFIG=configs/model_350m.yaml bash scripts/run_pipeline.sh runs/baseline-350m
```

出力先ごとにデータ、トークナイザ、チェックポイント、学習ログ、評価結果を保存します。標準設定は単一の 24〜32 GB GPU を想定しています。モデル寸法と学習条件は `configs/` の YAML で設定できます。SFT と RLVR は `--resume PATH/last.pt` で再開できます。

| 工程 | 実装と検証方法 |
| --- | --- |
| 問題生成 | 4 段階・18 テンプレート。関数名・引数・型・定数を変え、境界値と乱数入力で Rust の参照実装を実行します。train・val・test は関数名の集合も分離します。 |
| Rust 検証器 | タグ構造と危険な構文を確認し、コンパイルとテスト実行を別々の bubblewrap 環境で行います。コンパイル 3 秒、実行 1 秒、仮想記憶 512 MiB、出力 64 KiB。実行環境の自己診断に失敗した場合は採点を中断します。 |
| トークナイザとモデル | Qwen2 分割規則の Byte-level BPE、Qwen3 Dense の重み名と計算順、GQA・QK-Norm・RoPE を実装しています。KV キャッシュと CUDA のコンパイル済みデコードで複数候補を生成します。 |
| SFT | 参照解答から作った assistant 側の応答と EOS に損失をかけます。勾配蓄積、BF16、カリキュラム、独立した attention mask による sequence packing を利用できます。 |
| RLVR | 未学習の Level 1〜2 で pass@8 が 15%、形式遵守率が 95% をともに超えたチェックポイントから開始します。Dr. GRPO、DAPO の動的サンプリング・非対称クリップ・トークン単位の正規化を使用します。初期はテストの部分点を与え、後半は全テストの通過を求めます。 |
| 自己生成データ | 合格した応答を重複排除して `tier2.jsonl` に保存します。`python -m boku2.train.rft --help` で単独収集でき、SFT の `--init` と `--tier2` で Tier 1 に混ぜて再学習できます。 |
| 評価・配布 | 問題別の pass@k、形式遵守率、コンパイル率、思考トークン数を保存します。対応付きブートストラップで学習前後の差を測定します。HF、llama.cpp のトークン列・ロジット・貪欲生成の一致も検証できます。 |

各 CLI の引数は `--help` で確認できます。コンパイルの並列性能は `python -m boku2.verifier.rust_sandbox --count 32`、重みの書き出しは `bash scripts/export_gguf.sh CHECKPOINT TOKENIZER OUTPUT` で個別に実行できます。

## 評価結果

同梱モデルの SFT は Level 1〜2、RLVR は Level 1〜4 を使用しました。Level 1〜4 を均等に含む未学習の 40 問・各 8 候補で、pass@1 は SFT 後が 47.81%、RLVR 12 更新後が 47.19% でした。形式遵守率は 94.38% から 95.94% に上がりました。難易度別の失敗例、差の信頼区間、量子化の比較と再現条件を記録しています。[小規模実験のレポート](reports/mini/README.md)
