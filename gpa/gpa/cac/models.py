from django.db import models

class Student(models.Model):
    name = models.CharField(max_length=100)
    university = models.CharField(max_length=100)

class Course(models.Model):
    student = models.ForeignKey(Student, on_delete=models.CASCADE)
    name = models.CharField(max_length=100)
    credit_hours = models.FloatField()
    grade = models.CharField(max_length=2)

class SGPARecord(models.Model):
    student = models.ForeignKey(Student, on_delete=models.CASCADE)
    total_credits = models.FloatField()
    sgpa = models.FloatField()