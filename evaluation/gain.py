def gain(metric_value_a,metric_value_b):
    """
    compute gain (%) between two metric values 
    from course : gain = (val(A)-val(B))/val(B)  * 100
    args : 
      metric_value_a (float) : metric value of system A 
      metric_value_b (flaot) : metric value of system B 
   returns :
      flaot : gain percentage . positive mean A is better , negative means A is worse 

    
    """

    if metric_value_b == 0 :
        if metric_value_a == 0:
            return 0.0 
        
        return float('inf') if metric_value_a > 0 else float('-inf')
    gain = ((metric_value_a - metric_value_b)/ metric_value_b) * 100
    return gain 




#def gain_multiple
      

