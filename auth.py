"""Authentication UI helpers."""
import streamlit as st
from database import authenticate, register_user


def login_page():
    st.title("🔐 Smart ML Data Cleaner — Login")
    tab1, tab2 = st.tabs(["Login", "Register"])

    with tab1:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")
            if submitted:
                if not username or not password:
                    st.error("Please fill in all fields.")
                else:
                    user = authenticate(username, password)
                    if user:
                        st.session_state["user"] = user
                        st.success(f"Welcome, {username}!")
                        st.rerun()
                    else:
                        st.error("Invalid credentials.")

    with tab2:
        with st.form("register_form"):
            new_user = st.text_input("New Username")
            new_pass = st.text_input("New Password", type="password")
            role = st.selectbox("Role", ["user", "admin"])
            submitted = st.form_submit_button("Register")
            if submitted:
                if not new_user or not new_pass:
                    st.error("All fields are required.")
                elif register_user(new_user, new_pass, role):
                    st.success("Registered! Please log in.")
                else:
                    st.error("Username already exists.")


def logout_button():
    if st.sidebar.button("🚪 Logout"):
        for key in ["user", "df_original", "df_cleaned", "cleaning_report"]:
            st.session_state.pop(key, None)
        st.rerun()
