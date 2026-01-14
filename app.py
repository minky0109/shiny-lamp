import streamlit as st
import fitz  # PyMuPDF
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="문항 유사도 정밀 분석기", layout="wide")

st.title("📊 문항별 중복 검사 및 유사도 리포트")
st.markdown("---")

def get_problems(text):
    """문제 번호 패턴(예: 1., 2., [1번])을 기준으로 문제를 분리합니다."""
    # 다양한 문제 번호 패턴 대응 (숫자. 또는 [숫자])
    problems = re.split(r'\n(?=\d+[\.|\)])|(?<=\n)(?=\d+[\.|\)])|(?=\[\d+\])', text)
    return [p.strip() for p in problems if len(p.strip()) > 15]

def extract_text(file):
    doc = fitz.open(stream=file.read(), filetype="pdf")
    return "".join([page.get_text() for page in doc])

# 파일 업로드
col1, col2 = st.columns(2)
with col1:
    file_origin = st.file_uploader("📘 수특/평가원 PDF (기준)", type="pdf")
with col2:
    file_new = st.file_uploader("📝 출제자 PDF (검사 대상)", type="pdf")

if file_origin and file_new:
    text_origin = extract_text(file_origin)
    text_new = extract_text(file_new)
    
    list_origin = get_problems(text_origin)
    list_new = get_problems(text_new)

    st.success(f"기준 문항: {len(list_origin)}개 / 출제 문항: {len(list_new)}개 분석 완료")

    # 유사도 계산 및 데이터 정리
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
        
        # 표 구성을 위한 데이터 저장
        results.append({
            "문항 번호": f"{i+1}번 문항",
            "유사도(%)": round(best_score * 100, 1),
            "판정": "🚨 위험" if best_score > 0.7 else ("⚠️ 주의" if best_score > 0.4 else "✅ 안전"),
            "가장 유사한 본문": best_match[:50] + "...",
            "원본 전체": best_match,
            "출제 전체": new_p
        })

    # 1. 요약 표 보여주기
    df = pd.DataFrame(results)
    st.subheader("📋 전체 유사도 요약 리포트")
    # 표에서 필요한 부분만 출력
    st.dataframe(df[["문항 번호", "유사도(%)", "판정", "가장 유사한 본문"]], use_container_width=True)

    # 2. 상세 비교 섹션
    st.markdown("---")
    st.subheader("🔍 문항별 1:1 상세 비교 보러가기")
    
    selected_num = st.selectbox("상세히 비교할 문항 번호를 선택하세요:", df["문항 번호"])
    
    if selected_num:
        row = df[df["문항 번호"] == selected_num].iloc[0]
        
        c1, c2 = st.columns(2)
        with c1:
            st.info(f"**[출제된 {selected_num}]**")
            st.write(row["출제 전체"])
        with c2:
            st.success(f"**[가장 유사한 수특/평가원 문항]**")
            st.write(row["원본 전체"])
        
        st.progress(row["유사도(%)"] / 100)
        st.write(f"최종 유사도 점수: **{row['유사도(%)']}%**")