from pathlib import Path
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from control import plan_grasp, simulate, snapshot, Plan

st.set_page_config(page_title='촉각 예측과 그리퍼 제어', page_icon='🤏', layout='wide')
st.markdown('''<style>.block-container{max-width:1250px;padding-top:2rem}
[data-testid="stMetric"]{background:#eef4fa;padding:16px;border-radius:12px}
h1{letter-spacing:-1px}div.stButton>button{border-radius:10px}</style>''', unsafe_allow_html=True)
st.caption('VISION TO TOUCH / GRIPPER LAB')
st.title('시각 기반 촉각 예측과 그리퍼 제어')
st.write('물성 예측의 변동을 확인하고, 접촉 전 속도와 접촉 후 힘 제어를 비교합니다.')
st.info('연구용 시뮬레이션입니다. 이 웹 앱은 모터 명령을 전송하지 않습니다. 실제 예측값과 예시 입력은 별도로 표시합니다.')

with st.sidebar:
    st.header('실험 설정')
    mode = st.radio('입력 방식', ['예시 입력', '이미지 추론'])
    object_name = st.text_input('물체 이름', '시험 물체')
    st.caption('아래 물리량은 측정값 또는 시뮬레이션 가정입니다. 촉각 z-score에서 자동 환산하지 않습니다.')
    mass = st.number_input('질량 (kg)', .001, 5., .1, .01)
    mu = st.number_input('접촉면 마찰계수 μ', .01, 2., .5, .05)
    limit = st.number_input('핑거당 허용 힘 (N)', .05, 100., 3., .1)
    speed = st.slider('기본 접근 속도 (mm/s)', 1., 50., 15.)
    margin = st.slider('정적 하중 여유 계수', 1., 2., 1.2, .05)
    st.caption('두 핑거의 대칭 파지, 정적 하중을 가정합니다.')

tabs = st.tabs(['예측과 제어', '비교 실험', '연구 근거'])
z = spread = None
source = '예시 입력 — 모델 추론 아님'
with tabs[0]:
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader('1. 촉각 특성 확인')
        if mode == '예시 입력':
            st.caption(source)
            z = np.array([st.slider(label, -3., 3., value, .05) for label, value in
                          [('거칠기 z', .2), ('단단함 z', -.3), ('마찰 특성 z', .4)]])
            u = st.slider('가정한 예측 변동 (z)', 0., 2., .2, .05)
            spread = np.full(3, u)
        else:
            source = 'FCN-ResNet50 실제 추론'
            upload = st.file_uploader('물체 이미지', type=['png', 'jpg', 'jpeg', 'webp'])
            camera = st.checkbox('카메라로 촬영')
            photo = st.camera_input('물체 촬영') if camera else None
            current = photo or upload
            checkpoint = os.environ.get('GRIPPER_CHECKPOINT', str(Path(__file__).parent / 'checkpoints/best_epoch012_val0.6905.pt'))
            st.caption('학습 가중치는 README의 안내에 따라 서버에 별도 배치합니다.')
            xr = st.slider('관심 영역 가로 범위', 0., 1., (0., 1.), .05)
            yr = st.slider('관심 영역 세로 범위', 0., 1., (0., 1.), .05)
            if current:
                try:
                    im = Image.open(current).convert('RGB')
                    st.image(im, caption='입력 이미지', width='stretch')
                    import hashlib
                    identity = (hashlib.sha256(current.getvalue()).hexdigest(), xr, yr, object_name)
                    if st.button('이미지 분석', type='primary'):
                        from inference import predict_image
                        with st.spinner('FCN 모델 추론 중'):
                            result = predict_image(im, checkpoint, (xr[0], yr[0], xr[1], yr[1]))
                        st.session_state['inference'] = (identity, result)
                    cached = st.session_state.get('inference')
                    if cached and cached[0] == identity:
                        z, spread, maps, meta = cached[1]
                        st.caption(f"체크포인트: {meta['file']}")
                        channel = st.selectbox('예측 지도', ['거칠기', '단단함', '마찰 특성'])
                        field = maps[['거칠기', '단단함', '마찰 특성'].index(channel)]
                        lo, hi = float(field.min()), float(field.max())
                        st.image((field-lo)/(hi-lo+1e-8), caption=f'{channel} 상대 지도: {lo:.3f}~{hi:.3f} z', clamp=True, width='stretch')
                    st.caption('밝기 0.9, 1.0, 1.1배 입력의 관심 영역 중앙값 표준편차를 표시합니다. 실제 오차 확률이나 신뢰구간이 아닙니다.')
                except Exception as exc:
                    st.error(f'추론할 수 없습니다: {exc}')
        if z is not None:
            st.dataframe(pd.DataFrame({'특성':['거칠기','단단함','마찰 특성'], '예측 z':z, '변동 z':spread}), hide_index=True)
    with right:
        st.subheader('2. 계획을 저장하고 실행')
        if z is not None:
            uncertainty = float(max(spread))
            plan = plan_grasp(mass, mu, limit, uncertainty, speed, margin)
            a,b = st.columns(2)
            a.metric('핑거당 목표 힘', f'{plan.target_n:.2f} N')
            b.metric('접근 속도', f'{plan.speed_mm_s:.2f} mm/s')
            (st.success if plan.feasible else st.warning)(plan.reason)
            st.caption('속도 = 기본 속도 / (1 + 4 × 변동). 계수 4는 시연용 설정이며 실물 검증값이 아닙니다. 불확실성만으로 목표 힘을 높이지 않습니다.')
            if st.button('⚪ 예측과 계획 저장', type='primary'):
                saved = snapshot(z, spread, plan, source)
                saved.update(object_name=object_name, saved_at=datetime.now(timezone.utc).isoformat(),
                             mass_kg=mass, mu=mu, force_limit_n=limit, base_speed_mm_s=speed, margin=margin)
                st.session_state['saved'] = saved
                st.session_state.pop('trace', None)
        saved = st.session_state.get('saved')
        if saved:
            st.write(f"저장된 물체: **{saved['object_name']}**")
            st.caption('현재 입력을 바꿔도 저장값은 유지됩니다. 새 물체는 다시 저장하세요.')
            st.json(saved, expanded=False)
            feedback = st.checkbox('접촉 후 PID 피드백', value=True)
            if st.button('저장한 계획으로 시뮬레이션', disabled=not saved['plan']['feasible']):
                st.session_state['trace'] = simulate(Plan(**saved['plan']), saved['force_limit_n'], feedback)
            if st.button('🔵 저장값 초기화'):
                st.session_state.pop('saved', None)
                st.session_state.pop('trace', None)
                st.rerun()
            st.download_button('저장한 실험 조건 JSON', json.dumps(saved, ensure_ascii=False, indent=2), 'grasp_plan.json', 'application/json')
        if 'trace' in st.session_state:
            trace = pd.DataFrame(st.session_state['trace'])
            st.line_chart(trace.set_index('time_s')[['target_n','force_n','command_n']])
            st.caption('합성 1차 지연 플랜트의 결과입니다. 실제 센서 측정값이 아닙니다.')
            st.download_button('시뮬레이션 CSV', trace.to_csv(index=False), 'simulation.csv', 'text/csv')

with tabs[1]:
    st.subheader('같은 조건에서 제어 전략 비교')
    st.write('고정 초기값, 물리 조건 반영, 물리 조건과 예측 변동 반영을 비교합니다. 물성 z에서 물리량으로의 보정은 아직 없으므로 두 번째 전략은 입력한 μ를 사용합니다.')
    fixed_force = st.number_input('고정 전략의 핑거당 목표 힘 (N)', 0., 100., 1.)
    comparison_u = st.slider('비교할 예측 변동 (z)', 0., 2., .3, .05)
    base = plan_grasp(mass, mu, limit, 0., speed, margin)
    cautious = plan_grasp(mass, mu, limit, comparison_u, speed, margin)
    fixed = Plan(fixed_force if fixed_force <= limit else 0., base.required_n, speed, fixed_force <= limit, '고정값')
    data = []
    curves = {}
    for name, p in [('고정값', fixed), ('물리 조건', base), ('물리 조건 + 변동', cautious)]:
        frame = pd.DataFrame(simulate(p, limit))
        curves[name] = frame.force_n
        data.append({'전략':name, '목표 N':p.target_n, '속도 mm/s':p.speed_mm_s,
                     '계획 실행':p.feasible, '최대 힘 N':frame.force_n.max(),
                     '마지막 힘 오차 N':abs(p.target_n-frame.force_n.iloc[-1])})
    st.dataframe(pd.DataFrame(data), hide_index=True)
    st.line_chart(pd.DataFrame(curves).set_axis(frame.time_s))
    st.caption('이 모델은 물체 손상과 미끄러짐을 모사하지 않습니다. 성공률이나 손상률을 계산하지 않습니다.')
    st.subheader('실물 실험 기록 검토')
    template = 'strategy,object_id,success,slip,damage,stabilization_s,peak_force_n\n'
    st.download_button('기록 양식 CSV', template, 'experiment_template.csv', 'text/csv')
    log = st.file_uploader('작성한 실험 CSV', type=['csv'])
    if log:
        try:
            df = pd.read_csv(log)
            required = template.strip().split(',')
            if not set(required).issubset(df.columns) or df.empty:
                raise ValueError('양식의 모든 열과 최소 한 행이 필요합니다.')
            for col in ['success','slip','damage']:
                if not df[col].isin([0,1]).all(): raise ValueError(f'{col}은 0 또는 1이어야 합니다.')
            for col in ['stabilization_s','peak_force_n']:
                df[col] = pd.to_numeric(df[col], errors='raise')
                if not np.isfinite(df[col]).all() or (df[col]<0).any(): raise ValueError(f'{col} 값이 잘못되었습니다.')
            st.dataframe(df.groupby('strategy').agg(trials=('success','size'), success_rate=('success','mean'),
                         slip_rate=('slip','mean'), damage_rate=('damage','mean'), mean_stabilization_s=('stabilization_s','mean')))
            st.caption('업로드한 기록의 기술통계입니다. 조건별 물체 구성과 반복 횟수를 맞춰 비교하세요.')
        except Exception as exc: st.error(str(exc))

with tabs[2]:
    st.subheader('확인한 자료와 구현 범위')
    st.markdown(Path(__file__).with_name('RESEARCH.md').read_text(encoding='utf-8'))
