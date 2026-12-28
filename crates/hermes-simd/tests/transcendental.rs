//! Independent libm oracle over every executable target.
#![forbid(unsafe_code)]
use mnemosyne::counting::{measure, AllocationDelta, CountingAllocator};
#[global_allocator]
static ALLOCATOR: CountingAllocator<std::alloc::System> =
    CountingAllocator::new(std::alloc::System);
use hermes_simd::{dispatch_view, dispatch_view_to, SimdError, TargetId, Unaligned};

fn words() -> impl Iterator<Item = u64> {
    let mut x = 0x527b_177f_a0f5_4019_u64;
    std::iter::repeat_with(move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    })
}

macro_rules! corpus {
    ($name:ident,$t:ty,$bits:ty,$ln:path,$exp:path,$sin:path,$cos:path,$pow:path) => {
        #[test]
        fn $name(){
            type T=$t;
            let mut values=vec![99.,0.,-0.,T::NAN,-T::NAN,T::INFINITY,T::NEG_INFINITY,T::MAX,T::MIN,T::MIN_POSITIVE,T::from_bits(1),-T::from_bits(1)];
            for x in [1.,-1.,0.5,2.,core::f64::consts::FRAC_1_SQRT_2,
                core::f64::consts::LN_2*0.5,core::f64::consts::LN_2*1.5,80.,700.,709.782_712_893_384,-745.133_219_101_941_1] {
                let v=x as T;
                values.extend([v.next_down(),v,v.next_up()]);
            }
            for q in -20..=20 {
                let x=(f64::from(q)*core::f64::consts::FRAC_PI_4) as T;
                values.extend([x.next_down(),x,x.next_up()]);
            }
            for word in words().take(65_537){
                let u=(word>>11) as f64 / 9_007_199_254_740_992.;
                values.extend([T::from_bits(word as $bits),u as T, (14.*u-7.) as T, (1400.*u-700.) as T]);
            }
            let powers:Vec<T>=words().take(values.len()).enumerate().map(|(i,v)|match i%6{
                0=>-1.,1=>0.5,2=>0.,3=>3.,4=>-0.3,_=>T::from_bits(v as $bits)
            }).collect();
            let clean=|x:T| if x.is_nan(){T::NAN}else{x};
            for target in TargetId::supported_on_host(){
                for n in (0..=33).chain([127,257,values.len()-1]){
                    let input=&values[1..=n];
                    let view=dispatch_view_to::<T,Unaligned>(target,input).unwrap();
                    let mut out=vec![93.;n+2];
                    let mut extra=vec![93.;n+2];
                    let result=&mut out[1..=n];
                    let cosines=&mut extra[1..=n];
                    let ((),delta)=measure(||{
                        view.ln_into(result).unwrap();
                        view.exp_into(result).unwrap();
                        view.sin_into(result).unwrap();
                        view.cos_into(result).unwrap();
                        view.sin_cos_into(result,cosines).unwrap();
                        view.pow_into(&powers[..n],result).unwrap();
                    });
                    assert_eq!(delta, AllocationDelta::default());
                    let check=|method:&str,buf:&[T],i:usize,expected:T|{
                        assert_eq!(buf[i].to_bits(),clean(expected).to_bits(),"{target:?} {method} lane={i} input={:?} power={:?} actual={:?} expected={expected:?}",input[i],powers[i],buf[i]);
                    };
                    macro_rules! unary {
                        ($op:ident,$ref:path) => {{
                            view.$op(result).unwrap();
                            for (i,&x) in input.iter().enumerate(){check(stringify!($op),result,i,$ref(x));}
                        }}
                    }
                    unary!(ln_into,$ln);
                    unary!(exp_into,$exp);
                    unary!(sin_into,$sin);
                    unary!(cos_into,$cos);
                    view.sin_cos_into(result,cosines).unwrap();
                    for (i,&x) in input.iter().enumerate(){
                        check("pair.sin",result,i,$sin(x));
                        check("pair.cos",cosines,i,$cos(x));
                    }
                    for y in [&powers[..n],&vec![2.;n][..],&vec![-1.;n][..],&vec![0.5;n][..]]{
                        view.pow_into(y,result).unwrap();
                        for (i,&x) in input.iter().enumerate(){check("pow",result,i,$pow(x,y[i]));}
                    }
                    assert_eq!([out[0],out[n+1],extra[0],extra[n+1]].map(T::to_bits),[93.;4].map(T::to_bits));
                }
                eprintln!("{} {:?} {} lanes per long fixture, max ULP=0, allocation delta=0",stringify!($t),target,values.len()-1);
            }
            let view=dispatch_view::<T,Unaligned>(&[1.,2.]).unwrap();
            let mut out=[33.,44.];
            let mut other=[55.];
            assert_eq!(view.ln_into(&mut other),Err(SimdError::LengthMismatch));
            assert_eq!(view.pow_into(&[3.],&mut out),Err(SimdError::LengthMismatch));
            assert_eq!(view.sin_cos_into(&mut out,&mut other),Err(SimdError::LengthMismatch));
            assert_eq!(out.map(T::to_bits),[33.,44.].map(T::to_bits));
            assert_eq!(other.map(T::to_bits),[55.].map(T::to_bits));
        }
    }
}
corpus!(
    single,
    f32,
    u32,
    libm::logf,
    libm::expf,
    libm::sinf,
    libm::cosf,
    libm::powf
);
corpus!(
    double,
    f64,
    u64,
    libm::log,
    libm::exp,
    libm::sin,
    libm::cos,
    libm::pow
);
