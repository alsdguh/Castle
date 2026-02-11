import re
import os

def clean_namuwiki_text(file_path):
    if not os.path.exists(file_path):
        print(f"❌ '{file_path}' 파일이 없어.")
        return

    # 1. 파일 읽기
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 2. 청소 시작 (줄바꿈 건드리지 않음)
    
    # [1], [12] 같은 숫자 각주 제거
    content = re.sub(r'\[\d+\]', '', content)
    
    # [펼치기], [스포일러] 같은 기타 대괄호 태그 제거
    # (혹시 괄호 안의 내용은 살리고 싶으면 이 줄은 지워도 돼)
    content = re.sub(r'\[.*?\]', '', content)

    # 3. 저장하기
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)

    print(f"✅ '{file_path}' 청소 끝! (줄바꿈은 그대로 유지했어)")

if __name__ == "__main__":
    clean_namuwiki_text("castle_data.txt")