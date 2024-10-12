from django.shortcuts import render, redirect
from .models import Student, Course, SGPARecord
from .forms import StudentForm, CourseForm

def calculate_sgpa(grades):
    grade_mapping = {"A+": 4.0, "A": 4.0, "A-": 3.7, "B+": 3.3, "B": 3.0, "B-": 2.7, "C+": 2.3, "C": 2.0, "C-": 1.7, "D+": 1.3, "D": 1.0, "F": 0.0}
    total_credits = sum(course.credit_hours for course in grades)
    total_points = sum(grade_mapping[course.grade] * course.credit_hours for course in grades)
    return round(total_points / total_credits, 2) if total_credits > 0 else 0

def sgpa_calculator(request):
    if request.method == "POST":
        student_form = StudentForm(request.POST)
        course_form = CourseForm(request.POST)
        if student_form.is_valid() and course_form.is_valid():
            student = student_form.save()
            course = course_form.save(commit=False)
            course.student = student
            course.save()

            courses = Course.objects.filter(student=student)
            sgpa = calculate_sgpa(courses)
            total_credits = sum(course.credit_hours for course in courses)

            SGPARecord.objects.create(student=student, total_credits=total_credits, sgpa=sgpa)

            return render(request, 'result.html', {'student': student, 'sgpa': sgpa})

    else:
        student_form = StudentForm()
        course_form = CourseForm()

    return render(request, 'index.html', {'student_form': student_form, 'course_form': course_form})