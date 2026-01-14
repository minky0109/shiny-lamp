import streamlit as st
import fitz  # PyMuPDF
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="문항 유사도 정밀 분석기", layout="wide")

st.title("🔍 문항별 중복 검사 및 하이라이트 리포트")
st.markdown("---")

def get_problems(text):
    """문제 번호 패턴을 기준으로 문항을 분리합니다."""
    problems = re.split(r'\n(?=\d+[\.|\)])|(?<=\n)(?=\d+[\.|\)])|(?=\[\d+\])', text)
    return [p.strip() for p in problems if len(p.strip()) > 15]

def extract_text(file):
    """PDF에서 텍스트 추출"""
    doc = fitz.open(stream=file.read(), filetype="pdf")
    return "".join([page.get_text() for page in doc])

def highlight_common_words(text, reference_text):
    """두 텍스트에서 공통된 단어(3글자 이상)를 찾아 하이라이트 칠함"""
    # 비교 기준이 되는 단어 셋 만들기 (조사 등을 제외하기 위해 2글자 이상 권장)
    ref_words = set(re.findall(r'\b\w{2,}\b', reference_text))
    target_words = re.findall(r'\b\w{2,}\b', text)
    
    highlighted_text = text
    # 겹치는 단어들을 노란색 배경으로 치환
    for word in set(target_words):
        if word in ref_words:
            highlighted_text = re.sub(f'({word})', r'<mark style="background-color: yellow; padding: 2px; border-radius: 3px;">\1</mark>', highlighted_text)
    
    return highlighted_text

# 파일 업로드
col1, col2 = st.columns(2)
with col1:
    file_origin = st.file_uploader("📘 기준 파일 (수특/평가원 PDF)", type="pdf")
with col2:
    file_new = st.file_uploader("📝 대상 파일 (출제자 PDF)", type="pdf")

if file_origin and file_new:
    with st.spinner('문항을 분석하고 유사도를 계산하는 중...'):
        text_origin = extract_text(file_origin)
        text_new = extract_text(file_new)
        
        list_origin = get_problems(text_origin)
        list_new = get_problems(text_new)

        results = []
        vectorizer = TfidfVectorizer()
        
        for i, new_p in enumerate(list_new):
            best_score = 0
            best_match = "일치 항목 없음"
            
            for origin_p in list_origin:
                try:
                    tfidf = vectorizer.fit_transform([new_p, origin_p])
                    score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
                    if score > best_score:
                        best_score = score
                        best_match = origin_p
                except:
                    continue
            
            results.append({
                "번호": f"{i+1}번",
                "유사도": round(best_score * 100, 1),
                "판정": "🚨 위험" if best_score > 0.7 else ("⚠️ 주의" if best_score > 0.4 else "✅ 안전"),
                "상대 문항 요약": best_match[:40] + "...",
                "원본": best_match,
                "출제": new_p
            })

        df = pd.DataFrame(results)

        # 1. 요약 표 출력
        st.subheader("📋 전체 유사도 요약")
        st.dataframe(df[["번호", "유사도", "판정", "상대 문항 요약"]], use_container_width=True, hide_index=True)

        # 2. 상세 비교 (하이라이트 적용)
        st.markdown("---")
        st.subheader("🔍 문항 1:1 정밀 대조")
        
        selected_idx = st.selectbox("비교할 문항 번호를 선택하세요:", df.index, format_func=lambda x: df.iloc[x]["번호"])
        
        if selected_idx is not None:
            row = df.iloc[selected_idx]
            
            # 하이라이트 처리
            highlighted_origin = highlight_common_words(row["원본"], row["출제"])
            highlighted_new = highlight_common_words(row["출제"], row["원본"])
            
            c1, c2 = st.columns(2)
            with c1:
                st.info(f"**[출제 문항 {row['번호']}]**")
                st.markdown(f"<div style='border:1px solid #ddd; padding:15px; border-radius:10px; background-color:white; color:black;'>{highlighted_new}</div>", unsafe_allow_html=True)
            with c2:
                st.success("**[가장 유사한 기존 문항]**")
                st.markdown(f"<div style='border:1px solid #ddd; padding:15px; border-radius:10px; background-color:white; color:black;'>{highlighted_origin}</div>", unsafe_allow_html=True)
            
            st.write(f"💡 **분석 결과:** 두 문항은 약 **{row['유사도']}%** 일치합니다.")

        st.write(f"최종 유사도 점수: **{row['유사도(%)']}%**")
