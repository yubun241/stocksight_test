"""
setup_dirs.py
=============
model_test.py を実行する前に必要なディレクトリ構成を一括作成する。

実行方法:
    python setup_dirs.py

作成されるフォルダ:
    ../data/          銘柄ごとのOHLC CSV格納先
    ../category/      カテゴリ分類結果
        BOTTOM/
        UPTREND/
        DOWNTREND/
        TOP/
        RANGE/
    ../result/        検証結果CSV・JSON格納先
"""
import os

DIRS = [
    "../data",
    "../category/BOTTOM",
    "../category/UPTREND",
    "../category/DOWNTREND",
    "../category/TOP",
    "../category/RANGE",
    "../result",
]

def main():
    print("ディレクトリを作成します...\n")
    for d in DIRS:
        os.makedirs(d, exist_ok=True)
        print(f"  ✓ {os.path.abspath(d)}")
    print("\n完了。次のステップ:")
    print("  python model_test.py --fetch   # データ取得→検証→CSV出力")
    print("  python model_test.py --quick   # 高速モード（動作確認用）")

if __name__ == "__main__":
    main()
