import sqlite3
import json
from datetime import datetime

class Database:
    def __init__(self, db_name='student_data.db'):
        self.db_name = db_name
        self.init_database()
    
    def get_connection(self):
        conn = sqlite3.connect(self.db_name)
        conn.row_factory = sqlite3.Row
        return conn
    
    def init_database(self):
        """Initialize database with tables and sample data"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Create students table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS students (
                roll_number TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                branch TEXT NOT NULL,
                year INTEGER NOT NULL,
                email TEXT,
                phone TEXT,
                aadhar TEXT,
                attendance_percentage REAL,
                projects_completed INTEGER,
                project_details TEXT,
                certifications TEXT,
                marks TEXT,
                address TEXT,
                date_of_birth TEXT,
                guardian_name TEXT,
                guardian_phone TEXT
            )
        ''')
        
        # Create audit log table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_number TEXT,
                action TEXT,
                field_changed TEXT,
                old_value TEXT,
                new_value TEXT,
                timestamp TEXT,
                user TEXT
            )
        ''')
        
        # Check if we need to populate sample data
        cursor.execute('SELECT COUNT(*) FROM students')
        if cursor.fetchone()[0] == 0:
            self.populate_sample_data(cursor)
        
        conn.commit()
        conn.close()
    
    def populate_sample_data(self, cursor):
        """Populate database with sample student data"""
        sample_students = [
            {
                'roll_number': '202001234',
                'name': 'Rahul Sharma',
                'branch': 'Computer Science',
                'year': 3,
                'email': 'rahul.sharma@university.edu',
                'phone': '+91-9876543210',
                'aadhar': '1234-5678-9012',
                'attendance_percentage': 87.5,
                'projects_completed': 3,
                'project_details': json.dumps([
                    {'title': 'E-Commerce Website', 'grade': 'A'},
                    {'title': 'Machine Learning Model', 'grade': 'A+'},
                    {'title': 'Mobile App Development', 'grade': 'A'}
                ]),
                'certifications': json.dumps([
                    'AWS Certified Developer',
                    'Python Programming - Coursera',
                    'Data Structures and Algorithms'
                ]),
                'marks': json.dumps({
                    'Semester 1': {'CGPA': 8.5, 'subjects': {'Math': 85, 'Physics': 82, 'Programming': 90}},
                    'Semester 2': {'CGPA': 8.8, 'subjects': {'Data Structures': 92, 'DBMS': 88, 'OS': 85}},
                    'Semester 3': {'CGPA': 9.0, 'subjects': {'Algorithms': 95, 'Networks': 87, 'Web Dev': 93}},
                    'Semester 4': {'CGPA': 8.9, 'subjects': {'ML': 91, 'AI': 89, 'Cloud': 90}},
                    'Semester 5': {'CGPA': 9.2, 'subjects': {'Blockchain': 94, 'IoT': 92, 'Cyber Security': 90}}
                }),
                'address': '123 MG Road, Bangalore, Karnataka',
                'date_of_birth': '2002-05-15',
                'guardian_name': 'Mr. Vijay Sharma',
                'guardian_phone': '+91-9876543211'
            },
            {
                'roll_number': '202001235',
                'name': 'Priya Patel',
                'branch': 'Electronics and Communication',
                'year': 3,
                'email': 'priya.patel@university.edu',
                'phone': '+91-9876543220',
                'aadhar': '2234-5678-9012',
                'attendance_percentage': 92.3,
                'projects_completed': 4,
                'project_details': json.dumps([
                    {'title': 'IoT Smart Home System', 'grade': 'A+'},
                    {'title': 'Signal Processing Application', 'grade': 'A'},
                    {'title': 'Embedded Systems Project', 'grade': 'A+'},
                    {'title': 'Wireless Communication System', 'grade': 'A'}
                ]),
                'certifications': json.dumps([
                    'Cisco CCNA',
                    'Embedded Systems - NPTEL',
                    'IoT Specialization - Coursera'
                ]),
                'marks': json.dumps({
                    'Semester 1': {'CGPA': 9.0, 'subjects': {'Math': 90, 'Physics': 88, 'Electronics': 92}},
                    'Semester 2': {'CGPA': 9.2, 'subjects': {'Circuits': 93, 'Signals': 91, 'Digital': 94}},
                    'Semester 3': {'CGPA': 9.3, 'subjects': {'Microprocessors': 95, 'Communication': 92, 'Control': 90}},
                    'Semester 4': {'CGPA': 9.4, 'subjects': {'VLSI': 94, 'Embedded': 96, 'Networks': 92}},
                    'Semester 5': {'CGPA': 9.5, 'subjects': {'IoT': 97, 'Wireless': 94, 'Antenna': 93}}
                }),
                'address': '456 Park Street, Mumbai, Maharashtra',
                'date_of_birth': '2002-08-22',
                'guardian_name': 'Mr. Rajesh Patel',
                'guardian_phone': '+91-9876543221'
            },
            {
                'roll_number': '202001236',
                'name': 'Amit Kumar',
                'branch': 'Mechanical Engineering',
                'year': 2,
                'email': 'amit.kumar@university.edu',
                'phone': '+91-9876543230',
                'aadhar': '3234-5678-9012',
                'attendance_percentage': 78.5,
                'projects_completed': 2,
                'project_details': json.dumps([
                    {'title': 'CAD Design Project', 'grade': 'B+'},
                    {'title': 'Thermodynamics Analysis', 'grade': 'A'}
                ]),
                'certifications': json.dumps([
                    'AutoCAD Certification',
                    'SolidWorks Professional'
                ]),
                'marks': json.dumps({
                    'Semester 1': {'CGPA': 7.5, 'subjects': {'Math': 75, 'Physics': 78, 'Engineering Drawing': 80}},
                    'Semester 2': {'CGPA': 7.8, 'subjects': {'Mechanics': 80, 'Materials': 76, 'Manufacturing': 82}},
                    'Semester 3': {'CGPA': 8.0, 'subjects': {'Thermodynamics': 85, 'Fluid Mechanics': 78, 'Machine Design': 80}}
                }),
                'address': '789 Civil Lines, Delhi',
                'date_of_birth': '2003-03-10',
                'guardian_name': 'Mrs. Sunita Kumar',
                'guardian_phone': '+91-9876543231'
            },
            {
                'roll_number': '202001237',
                'name': 'Sneha Reddy',
                'branch': 'Computer Science',
                'year': 4,
                'email': 'sneha.reddy@university.edu',
                'phone': '+91-9876543240',
                'aadhar': '4234-5678-9012',
                'attendance_percentage': 95.0,
                'projects_completed': 5,
                'project_details': json.dumps([
                    {'title': 'AI Chatbot', 'grade': 'A+'},
                    {'title': 'Blockchain Application', 'grade': 'A+'},
                    {'title': 'Cloud Computing Project', 'grade': 'A'},
                    {'title': 'Big Data Analytics', 'grade': 'A+'},
                    {'title': 'Cybersecurity Framework', 'grade': 'A'}
                ]),
                'certifications': json.dumps([
                    'Google Cloud Professional',
                    'Microsoft Azure Fundamentals',
                    'Certified Ethical Hacker',
                    'Deep Learning Specialization - Coursera'
                ]),
                'marks': json.dumps({
                    'Semester 1': {'CGPA': 9.5, 'subjects': {'Math': 95, 'Physics': 93, 'Programming': 98}},
                    'Semester 2': {'CGPA': 9.6, 'subjects': {'Data Structures': 97, 'DBMS': 95, 'OS': 94}},
                    'Semester 3': {'CGPA': 9.7, 'subjects': {'Algorithms': 98, 'Networks': 96, 'Web Dev': 97}},
                    'Semester 4': {'CGPA': 9.8, 'subjects': {'ML': 99, 'AI': 97, 'Cloud': 96}},
                    'Semester 5': {'CGPA': 9.8, 'subjects': {'Blockchain': 98, 'IoT': 97, 'Cyber Security': 98}},
                    'Semester 6': {'CGPA': 9.9, 'subjects': {'Big Data': 99, 'Distributed Systems': 98, 'Advanced AI': 99}}
                }),
                'address': '321 Jubilee Hills, Hyderabad, Telangana',
                'date_of_birth': '2001-11-05',
                'guardian_name': 'Dr. Ramesh Reddy',
                'guardian_phone': '+91-9876543241'
            },
            {
                'roll_number': '202001238',
                'name': 'Vikram Singh',
                'branch': 'Civil Engineering',
                'year': 3,
                'email': 'vikram.singh@university.edu',
                'phone': '+91-9876543250',
                'aadhar': '5234-5678-9012',
                'attendance_percentage': 82.0,
                'projects_completed': 3,
                'project_details': json.dumps([
                    {'title': 'Bridge Design Project', 'grade': 'A'},
                    {'title': 'Structural Analysis', 'grade': 'B+'},
                    {'title': 'Urban Planning Model', 'grade': 'A'}
                ]),
                'certifications': json.dumps([
                    'STAAD Pro Certification',
                    'Project Management - PMP'
                ]),
                'marks': json.dumps({
                    'Semester 1': {'CGPA': 8.0, 'subjects': {'Math': 80, 'Physics': 82, 'Engineering Mechanics': 85}},
                    'Semester 2': {'CGPA': 8.2, 'subjects': {'Surveying': 84, 'Materials': 80, 'Structures': 86}},
                    'Semester 3': {'CGPA': 8.3, 'subjects': {'Concrete': 85, 'Steel': 83, 'Geotechnical': 82}},
                    'Semester 4': {'CGPA': 8.4, 'subjects': {'Transportation': 86, 'Hydraulics': 84, 'Environmental': 83}},
                    'Semester 5': {'CGPA': 8.5, 'subjects': {'Design': 88, 'Construction': 85, 'Management': 84}}
                }),
                'address': '654 Cantonment, Pune, Maharashtra',
                'date_of_birth': '2002-07-18',
                'guardian_name': 'Col. Rajveer Singh',
                'guardian_phone': '+91-9876543251'
            }
        ]
        
        for student in sample_students:
            cursor.execute('''
                INSERT INTO students VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                student['roll_number'], student['name'], student['branch'], student['year'],
                student['email'], student['phone'], student['aadhar'], student['attendance_percentage'],
                student['projects_completed'], student['project_details'], student['certifications'],
                student['marks'], student['address'], student['date_of_birth'],
                student['guardian_name'], student['guardian_phone']
            ))
    
    def get_student(self, roll_number):
        """Get student information by roll number"""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM students WHERE roll_number = ?', (roll_number,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            student = dict(row)
            # Parse JSON fields
            if student['project_details']:
                student['project_details'] = json.loads(student['project_details'])
            if student['certifications']:
                student['certifications'] = json.loads(student['certifications'])
            if student['marks']:
                student['marks'] = json.loads(student['marks'])
            return student
        return None
    
    def update_student(self, roll_number, field, value, user='HoD'):
        """Update a specific field for a student"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Get old value for audit log
        cursor.execute(f'SELECT {field} FROM students WHERE roll_number = ?', (roll_number,))
        old_value = cursor.fetchone()
        old_value = old_value[0] if old_value else None
        
        # Update the field
        cursor.execute(f'UPDATE students SET {field} = ? WHERE roll_number = ?', (value, roll_number))
        
        # Log the change
        cursor.execute('''
            INSERT INTO audit_log (roll_number, action, field_changed, old_value, new_value, timestamp, user)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (roll_number, 'UPDATE', field, str(old_value), str(value), datetime.now().isoformat(), user))
        
        conn.commit()
        conn.close()
        return True
    
    def get_all_roll_numbers(self):
        """Get list of all roll numbers"""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT roll_number, name FROM students ORDER BY roll_number')
        students = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return students
