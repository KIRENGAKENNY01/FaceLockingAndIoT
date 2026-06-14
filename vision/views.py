from django.shortcuts import render

def dashboard_view(request):
    return render(request, 'vision/dashboard.html', {
        'team_id': 'third_team',
        'broker_ip': '157.173.101.159'
    })
