import streamlit as st
from chatbot import get_response
from ai_response import get_ai_response
from model import predict_marks, plot_graph, plot_comparison, get_model_results

# ✅ Must be FIRST Streamlit call
st.set_page_config(page_title="College Assistant", page_icon="🎓", layout="centered")

st.markdown("""
    <style>
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-size: 16px;
        border-radius: 10px;
    }
    .best-model {
        background-color: #e8f5e9;
        border-left: 5px solid #4CAF50;
        padding: 10px 16px;
        border-radius: 6px;
        font-size: 15px;
        margin-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# ── Two Tabs ───────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["📊 Performance Predictor", "🧪 Model Comparison"])


# ══════════════════════════════════════════════════════════════════════
# TAB 1 — PERFORMANCE PREDICTOR
# ══════════════════════════════════════════════════════════════════════
with tab1:
    st.title("🎓 Student Performance Predictor")
    st.write("Predict your marks based on study habits")

    hours      = st.slider("📚 Study Hours per Day", 0, 12, 5)
    sleep      = st.slider("😴 Sleep Hours per Day", 0, 10, 7)
    attendance = st.slider("🏫 Attendance (%)", 0, 100, 75)

    # Show which model is being used
    _, best = get_model_results()
    st.caption(f"🔬 Prediction powered by: **{best}** (best model from comparison)")

    if st.button("Predict Performance"):
        result = predict_marks(hours, sleep, attendance)
        st.success(f"📊 Predicted Marks: **{result:.2f} / 100**")

        # Initialize chat session for this prediction
        if "performance_chat" not in st.session_state:
            st.session_state.performance_chat = []
        
        st.session_state.performance_chat = []
        st.session_state.prediction_context = {
            "marks": result,
            "hours": hours,
            "sleep": sleep,
            "attendance": attendance
        }

        # Show improvement plan
        st.subheader("📋 Your Improvement Plan")
        
        improvement_plan = ""
        if result >= 80:
            st.balloons()
            st.info("🌟 Excellent! Keep it up!")
            improvement_plan = """
### Keep Maintaining Excellence! 🌟
Your current performance is outstanding. Here's how to sustain and improve further:

**✅ What You're Doing Right:**
- Your study routine of {hours} hours/day is solid
- You're getting {sleep} hours of sleep (optimal for learning)
- Your attendance of {attendance}% shows commitment

**🚀 Next Level Strategies:**
1. **Diversify Learning Methods**: Try active recall and spaced repetition
2. **Quality over Quantity**: Focus on focused study sessions without distractions
3. **Peer Teaching**: Explain concepts to classmates to reinforce your understanding
4. **Practice Problems**: Work on challenging problems from competitive exams
5. **Consistency**: Maintain this discipline throughout the semester
            """
        elif result >= 60:
            st.info("👍 Good performance. A little more effort can get you to the top!")
            improvement_plan = """
### You're on the Right Track! 👍
With some strategic improvements, you can reach 80+ marks. Here's your roadmap:

**Current Strengths:**
- Study routine: {hours} hours/day
- Sleep schedule: {sleep} hours (good recovery time)
- Attendance: {attendance}%

**💡 Recommended Actions:**
1. **Increase Study Hours**: Gradually increase to 6-7 hours/day (add 30 mins every week)
2. **Optimize Sleep**: Maintain consistent {sleep} hour sleep schedule
3. **Boost Attendance**: Aim for 90%+ attendance (you're at {attendance}%)
4. **Active Learning**: Don't just read - solve problems, take tests, make notes
5. **Weak Area Focus**: Identify and spend extra time on challenging topics
            """
        elif result >= 40:
            st.warning("⚠️ Average performance. Try increasing your study hours.")
            improvement_plan = """
### Time to Step Up! ⚠️
Your performance can be significantly improved with focused effort. Here's your action plan:

**Current Situation:**
- Study Hours: {hours}/day (needs improvement)
- Sleep: {sleep} hours (good)
- Attendance: {attendance}%

**🎯 Immediate Actions Required:**
1. **Increase Study Time**: Aim for 7-8 hours/day of focused study
2. **Maintain Sleep**: Continue your {sleep} hour sleep (crucial for learning)
3. **Perfect Attendance**: Increase to 95%+ - Don't miss classes
4. **Study Plan**: Create a weekly schedule with specific topics to cover
5. **Get Help**: Join study groups, ask teachers for clarification
6. **Remove Distractions**: Study in quiet environment without phone/social media

**Timeline:** Implement these changes in next 2 weeks to see improvement
            """
        else:
            st.error("❗ Low predicted score. Focus on attendance and study time.")
            improvement_plan = """
### You Need Immediate Action! ❗
Your current trajectory needs significant improvement. Here's your recovery plan:

**Critical Issues:**
- Study Hours: {hours}/day (critically low)
- Sleep: {sleep} hours (review sleep quality)
- Attendance: {attendance}% (concerning)

**🔥 Emergency Action Plan:**
1. **Critical Priority - Study**: Increase to minimum 8-10 hours/day immediately
2. **Attend Every Class**: Reach 100% attendance starting today
3. **Quality Sleep**: Ensure {sleep} hour uninterrupted sleep for better focus
4. **Structured Learning**: 
   - Morning: Review lecture notes (2 hours)
   - Afternoon: Solve problems (2 hours)
   - Evening: Practice more problems (3 hours)
   - Night: Revision (1-2 hours)
5. **Get Support**: Talk to your teachers, consider tuition or study groups
6. **Health Check**: If sleep deprived, see a doctor

**Deadline:** Your situation is urgent - implement by tomorrow!
            """

        # Format the plan with actual values
        improvement_plan = improvement_plan.format(
            hours=hours,
            sleep=sleep,
            attendance=attendance
        )
        
        st.markdown(improvement_plan)

        # Continue in Chat Button
        st.divider()
        if st.button("💬 Continue in Chat"):
            st.session_state.show_chat = True
            st.rerun()

    # Show chat if activated
    if "show_chat" in st.session_state and st.session_state.show_chat:
        st.divider()
        st.subheader("💬 Discuss Your Performance")
        
        if "performance_chat" not in st.session_state:
            st.session_state.performance_chat = []
        
        # Display chat history
        for msg in st.session_state.performance_chat:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        # Chat input
        user_input = st.chat_input("Ask about your performance or study strategies...")

        if user_input:
            with st.chat_message("user"):
                st.write(user_input)
            st.session_state.performance_chat.append({"role": "user", "content": user_input})

            # Get AI response considering the prediction context
            context_info = st.session_state.get("prediction_context", {})
            # ✅ FIX: safely format marks — avoids crash when marks is not yet a float
            marks_val = context_info.get("marks")
            marks_str = f"{marks_val:.2f}" if isinstance(marks_val, float) else "N/A"
            context_msg = (
                f"\nStudent's Performance Context: Marks: {marks_str}/100, "
                f"Study Hours: {context_info.get('hours', 'N/A')}/day, "
                f"Sleep: {context_info.get('sleep', 'N/A')}h, "
                f"Attendance: {context_info.get('attendance', 'N/A')}%"
            )

            response = get_response(user_input)
            if response is None:
                response = get_ai_response(user_input + context_msg)

            with st.chat_message("assistant"):
                st.write(response)
            st.session_state.performance_chat.append({"role": "assistant", "content": response})

    st.subheader("📈 Study Hours vs Marks Trend")
    st.pyplot(plot_graph())


# ══════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════
with tab2:
    st.title("🧪 ML Model Comparison")
    st.write("Comparing 4 machine learning models using **5-Fold Cross Validation** on 200 student records.")

    results, best = get_model_results()

    # Best model highlight
    st.markdown(f"""
        <div class="best-model">
            ✅ <strong>Best Model: {best}</strong> — Highest R² Score
        </div>
    """, unsafe_allow_html=True)

    # Metrics table
    st.subheader("📋 Metrics Table")
    import pandas as pd
    df_results = pd.DataFrame(results).T.reset_index()
    df_results.columns = ["Model", "R² Score", "MAE", "RMSE"]
    df_results = df_results.sort_values("R² Score", ascending=False).reset_index(drop=True)

    # Highlight best row
    def highlight_best(row):
        if row["Model"] == best:
            return ["background-color: #e8f5e9"] * len(row)
        return [""] * len(row)

    st.dataframe(df_results.style.apply(highlight_best, axis=1), use_container_width=True)

    # Bar charts
    st.subheader("📊 Visual Comparison")
    st.pyplot(plot_comparison(results))

    # Explanation
    with st.expander("ℹ️ How to read these metrics"):
        st.markdown("""
        | Metric | Meaning | Best when |
        |--------|---------|-----------|
        | **R² Score** | How well the model explains variance in marks | **Higher** (max 1.0) |
        | **MAE** | Average error in marks prediction | **Lower** |
        | **RMSE** | Penalizes larger errors more heavily | **Lower** |

        **5-Fold Cross Validation** means the dataset is split 5 times — each time a different
        portion is used for testing — so the results are reliable and not just lucky on one split.
        """)