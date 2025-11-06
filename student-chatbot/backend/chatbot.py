import re
import json
from database import Database

class StudentChatbot:
    def __init__(self):
        self.db = Database()
        self.context = {}
        
    def process_message(self, message, session_id='default'):
        """Process user message and generate AI-like response"""
        message = message.strip()
        
        # Initialize session context if not exists
        if session_id not in self.context:
            self.context[session_id] = {'current_roll': None, 'conversation_history': []}
        
        session = self.context[session_id]
        session['conversation_history'].append({'role': 'user', 'content': message})
        
        # Check if message is a roll number
        roll_match = re.match(r'^(\d{9})$', message)
        if roll_match:
            roll_number = roll_match.group(1)
            response = self.handle_roll_number(roll_number, session)
            session['conversation_history'].append({'role': 'assistant', 'content': response['message']})
            return response
        
        # Check if user wants to switch student
        if any(keyword in message.lower() for keyword in ['new student', 'another student', 'different student', 'switch']):
            session['current_roll'] = None
            response = {
                'message': "Sure! Please enter the roll number of the student you'd like to query.",
                'type': 'prompt'
            }
            session['conversation_history'].append({'role': 'assistant', 'content': response['message']})
            return response
        
        # Check if user wants to update data
        if any(keyword in message.lower() for keyword in ['update', 'modify', 'change', 'edit']):
            if session['current_roll']:
                response = {
                    'message': f"I can help you update information for student {session['current_roll']}. What would you like to update? You can update: phone number, email, attendance, marks, projects, certifications, or address.",
                    'type': 'update_prompt',
                    'roll_number': session['current_roll']
                }
                session['conversation_history'].append({'role': 'assistant', 'content': response['message']})
                return response
            else:
                response = {
                    'message': "Please first enter a student's roll number to update their information.",
                    'type': 'error'
                }
                session['conversation_history'].append({'role': 'assistant', 'content': response['message']})
                return response
        
        # If we have a current student, process query about them
        if session['current_roll']:
            response = self.handle_query(message, session['current_roll'], session)
            session['conversation_history'].append({'role': 'assistant', 'content': response['message']})
            return response
        
        # No context - ask for roll number
        response = {
            'message': "Hello! I'm your AI assistant for student information. Please enter a student's roll number to get started.",
            'type': 'prompt'
        }
        session['conversation_history'].append({'role': 'assistant', 'content': response['message']})
        return response
    
    def handle_roll_number(self, roll_number, session):
        """Handle when user enters a roll number"""
        student = self.db.get_student(roll_number)
        
        if not student:
            return {
                'message': f"I couldn't find any student with roll number {roll_number}. Please check the roll number and try again. Would you like to see a list of available students?",
                'type': 'error',
                'suggestions': ['Show all students', 'Try another roll number']
            }
        
        session['current_roll'] = roll_number
        
        message = f"Hello! I found **{student['name']}** (Roll No: {roll_number}).\n\n"
        message += f"📚 **Branch:** {student['branch']} | **Year:** {student['year']}\n\n"
        message += "What information would you like to know? I can help you with:\n\n"
        
        quick_actions = [
            {'label': '📊 Marks/Grades', 'value': 'marks'},
            {'label': '📱 Phone Number', 'value': 'phone'},
            {'label': '🆔 Aadhar Number', 'value': 'aadhar'},
            {'label': '📁 Projects', 'value': 'projects'},
            {'label': '🏆 Certifications', 'value': 'certifications'},
            {'label': '📅 Attendance', 'value': 'attendance'},
            {'label': '👤 Personal Details', 'value': 'personal'},
            {'label': '✏️ Update Information', 'value': 'update'}
        ]
        
        return {
            'message': message,
            'type': 'student_found',
            'student': student,
            'quick_actions': quick_actions
        }
    
    def handle_query(self, query, roll_number, session):
        """Handle queries about student information"""
        student = self.db.get_student(roll_number)
        
        if not student:
            return {
                'message': "Sorry, I couldn't retrieve the student information. Please try again.",
                'type': 'error'
            }
        
        query_lower = query.lower()
        
        # Marks/Grades query
        if any(keyword in query_lower for keyword in ['marks', 'grades', 'cgpa', 'score', 'semester', 'result']):
            return self.get_marks_info(student)
        
        # Phone number query
        elif any(keyword in query_lower for keyword in ['phone', 'mobile', 'contact number', 'call']):
            return self.get_phone_info(student)
        
        # Aadhar query
        elif any(keyword in query_lower for keyword in ['aadhar', 'aadhaar', 'id', 'identification']):
            return self.get_aadhar_info(student)
        
        # Projects query
        elif any(keyword in query_lower for keyword in ['project', 'assignment', 'work']):
            return self.get_projects_info(student)
        
        # Certifications query
        elif any(keyword in query_lower for keyword in ['certification', 'certificate', 'achievement', 'award']):
            return self.get_certifications_info(student)
        
        # Attendance query
        elif any(keyword in query_lower for keyword in ['attendance', 'present', 'absent', 'class']):
            return self.get_attendance_info(student)
        
        # Personal details query
        elif any(keyword in query_lower for keyword in ['personal', 'detail', 'info', 'profile', 'about', 'address', 'guardian', 'parent', 'dob', 'birth']):
            return self.get_personal_info(student)
        
        # Email query
        elif any(keyword in query_lower for keyword in ['email', 'mail']):
            return self.get_email_info(student)
        
        # Show all students
        elif any(keyword in query_lower for keyword in ['all students', 'list students', 'show students']):
            return self.get_all_students()
        
        # General/unclear query - provide helpful response
        else:
            message = f"I'm here to help you with information about **{student['name']}** (Roll No: {roll_number}).\n\n"
            message += "I can provide details about:\n"
            message += "• 📊 Academic marks and CGPA\n"
            message += "• 📱 Contact information (phone, email)\n"
            message += "• 🆔 Aadhar number\n"
            message += "• 📁 Projects completed\n"
            message += "• 🏆 Certifications and achievements\n"
            message += "• 📅 Attendance record\n"
            message += "• 👤 Personal and family details\n\n"
            message += "What would you like to know?"
            
            return {
                'message': message,
                'type': 'clarification',
                'quick_actions': [
                    {'label': '📊 Marks', 'value': 'marks'},
                    {'label': '📁 Projects', 'value': 'projects'},
                    {'label': '🏆 Certifications', 'value': 'certifications'},
                    {'label': '👤 Personal Details', 'value': 'personal'}
                ]
            }
    
    def get_marks_info(self, student):
        """Get marks and grades information"""
        marks = student.get('marks', {})
        
        if not marks:
            return {
                'message': f"No marks data available for **{student['name']}**.",
                'type': 'info'
            }
        
        message = f"📊 **Academic Performance for {student['name']}**\n\n"
        
        total_cgpa = 0
        semester_count = 0
        
        for semester, data in marks.items():
            cgpa = data.get('CGPA', 'N/A')
            subjects = data.get('subjects', {})
            
            message += f"**{semester}:** CGPA {cgpa}\n"
            for subject, score in subjects.items():
                message += f"  • {subject}: {score}\n"
            message += "\n"
            
            if isinstance(cgpa, (int, float)):
                total_cgpa += cgpa
                semester_count += 1
        
        if semester_count > 0:
            avg_cgpa = total_cgpa / semester_count
            message += f"**Overall CGPA:** {avg_cgpa:.2f}\n"
        
        return {
            'message': message,
            'type': 'info',
            'data': marks
        }
    
    def get_phone_info(self, student):
        """Get phone number information"""
        phone = student.get('phone', 'Not available')
        message = f"📱 **Contact Number for {student['name']}**\n\n"
        message += f"Phone: {phone}"
        
        return {
            'message': message,
            'type': 'info',
            'data': {'phone': phone}
        }
    
    def get_aadhar_info(self, student):
        """Get Aadhar information"""
        aadhar = student.get('aadhar', 'Not available')
        message = f"🆔 **Aadhar Number for {student['name']}**\n\n"
        message += f"Aadhar: {aadhar}"
        
        return {
            'message': message,
            'type': 'info',
            'data': {'aadhar': aadhar}
        }
    
    def get_projects_info(self, student):
        """Get projects information"""
        projects = student.get('project_details', [])
        count = student.get('projects_completed', 0)
        
        message = f"📁 **Projects by {student['name']}**\n\n"
        message += f"Total Projects Completed: **{count}**\n\n"
        
        if projects:
            for i, project in enumerate(projects, 1):
                title = project.get('title', 'Untitled')
                grade = project.get('grade', 'N/A')
                message += f"{i}. **{title}** - Grade: {grade}\n"
        else:
            message += "No project details available."
        
        return {
            'message': message,
            'type': 'info',
            'data': {'projects': projects, 'count': count}
        }
    
    def get_certifications_info(self, student):
        """Get certifications information"""
        certifications = student.get('certifications', [])
        
        message = f"🏆 **Certifications for {student['name']}**\n\n"
        
        if certifications:
            for i, cert in enumerate(certifications, 1):
                message += f"{i}. {cert}\n"
        else:
            message += "No certifications recorded."
        
        return {
            'message': message,
            'type': 'info',
            'data': {'certifications': certifications}
        }
    
    def get_attendance_info(self, student):
        """Get attendance information"""
        attendance = student.get('attendance_percentage', 'Not available')
        
        message = f"📅 **Attendance Record for {student['name']}**\n\n"
        message += f"Attendance Percentage: **{attendance}%**\n\n"
        
        if isinstance(attendance, (int, float)):
            if attendance >= 90:
                message += "✅ Excellent attendance!"
            elif attendance >= 75:
                message += "✓ Good attendance."
            else:
                message += "⚠️ Attendance below required threshold (75%)."
        
        return {
            'message': message,
            'type': 'info',
            'data': {'attendance': attendance}
        }
    
    def get_personal_info(self, student):
        """Get personal details"""
        message = f"👤 **Personal Details for {student['name']}**\n\n"
        message += f"**Name:** {student.get('name', 'N/A')}\n"
        message += f"**Roll Number:** {student.get('roll_number', 'N/A')}\n"
        message += f"**Branch:** {student.get('branch', 'N/A')}\n"
        message += f"**Year:** {student.get('year', 'N/A')}\n"
        message += f"**Date of Birth:** {student.get('date_of_birth', 'N/A')}\n"
        message += f"**Email:** {student.get('email', 'N/A')}\n"
        message += f"**Phone:** {student.get('phone', 'N/A')}\n"
        message += f"**Address:** {student.get('address', 'N/A')}\n\n"
        message += f"**Guardian Information:**\n"
        message += f"  • Name: {student.get('guardian_name', 'N/A')}\n"
        message += f"  • Phone: {student.get('guardian_phone', 'N/A')}\n"
        
        return {
            'message': message,
            'type': 'info',
            'data': student
        }
    
    def get_email_info(self, student):
        """Get email information"""
        email = student.get('email', 'Not available')
        message = f"📧 **Email for {student['name']}**\n\n"
        message += f"Email: {email}"
        
        return {
            'message': message,
            'type': 'info',
            'data': {'email': email}
        }
    
    def get_all_students(self):
        """Get list of all students"""
        students = self.db.get_all_roll_numbers()
        
        message = "📋 **All Students in Database**\n\n"
        for student in students:
            message += f"• {student['roll_number']} - {student['name']}\n"
        
        message += "\nEnter any roll number to view their details."
        
        return {
            'message': message,
            'type': 'list',
            'data': students
        }
